"""
YOLO Detection Gap Diagnostic Toolkit
======================================
Three diagnostic tools to identify WHY your YOLO-pose model fails
to detect the aircraft at medium range (2–7s).

Tool 1: diagnose_video_detections()
    Run YOLO on every video frame, log ALL raw outputs including
    "failed" frames — bbox conf, keypoint count, bbox size.
    This answers: "Is YOLO seeing the aircraft but below threshold?"

Tool 2: analyze_training_distribution()
    Parse all YOLO-format label files and plot the bounding box
    size distribution. This answers: "Is there a scale gap in
    the training data?"

Tool 3: compare_inference_scales()
    Run YOLO at multiple resolutions (640/1280/1920) and compare
    detection rates. This answers: "Does higher resolution fix
    the gap?"

Usage:
    python yolo_diagnostic.py --tool 1 --video PATH --model PATH
    python yolo_diagnostic.py --tool 2 --labels PATH --img-size 2560 1440
    python yolo_diagnostic.py --tool 3 --video PATH --model PATH

Author: Diagnostic toolkit for aircraft landing pose estimation
Python 3.10+ | Ultralytics | OpenCV | Matplotlib
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

# ═══════════════════════════════════════════════════════════════
# TOOL 1: Per-Frame YOLO Raw Output Diagnostic
# ═══════════════════════════════════════════════════════════════
def diagnose_video_detections(video_path, model_path, output_dir,
                               imgsz=640, conf_thresh=0.001,
                               num_keypoints=8, fps=60.0):
    """
    Run YOLO-pose on every video frame and log ALL raw outputs,
    including detections below the normal confidence threshold.

    KEY INSIGHT: By setting conf_thresh=0.001 (effectively zero),
    we see EVERYTHING the model outputs. This reveals whether
    the 2-7s gap is caused by:
      (a) No detection at all (model truly doesn't see the aircraft)
      (b) Low-confidence detection (model sees it but isn't sure)
      (c) Detection exists but keypoints are missing/low-quality

    Output:
      - CSV with per-frame: bbox_conf, bbox_w, bbox_h, n_keypoints_above_X, etc.
      - Summary plot showing detection confidence over time
      - Annotated "gap frames" saved as images for visual inspection
    """
    from ultralytics import YOLO

    print("=" * 65)
    print("  TOOL 1: Per-Frame YOLO Detection Diagnostic")
    print("=" * 65)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gap_dir = output_dir / "gap_frames"
    gap_dir.mkdir(exist_ok=True)

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {vid_w}x{vid_h}, {total_frames} frames")
    print(f"  Inference size: {imgsz}px")
    print(f"  Conf threshold for logging: {conf_thresh}")

    # ── CSV output ────────────────────────────────────────────
    csv_path = output_dir / "detection_diagnostic.csv"
    csv_fields = [
        "frame", "time_s",
        "n_detections",          # total YOLO detections in frame
        "best_bbox_conf",        # highest bbox confidence
        "best_bbox_w_px",        # bbox width in original pixels
        "best_bbox_h_px",        # bbox height in original pixels
        "best_bbox_area_px",     # bbox area
        "best_bbox_w_640",       # bbox width at 640px inference scale
        "n_kpts_total",          # total keypoints detected
        "n_kpts_above_005",      # keypoints with conf > 0.05
        "n_kpts_above_030",      # keypoints with conf > 0.30
        "n_kpts_above_050",      # keypoints with conf > 0.50
        "mean_kpt_conf",         # average keypoint confidence
        "min_kpt_conf",          # minimum keypoint confidence
        "kpt_spread_px",         # max pairwise distance between keypoints
        "detection_status",      # "good" / "low_conf" / "no_kpts" / "none"
    ]

    records = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO with extremely low conf to catch everything
        results = model.predict(
            frame, verbose=False,
            conf=conf_thresh,  # near-zero to see all detections
            imgsz=imgsz,
            max_det=10,        # allow multiple detections
        )

        rec = {
            "frame": frame_idx,
            "time_s": f"{frame_idx / fps:.3f}",
            "n_detections": 0,
            "best_bbox_conf": 0.0,
            "best_bbox_w_px": 0.0,
            "best_bbox_h_px": 0.0,
            "best_bbox_area_px": 0.0,
            "best_bbox_w_640": 0.0,
            "n_kpts_total": 0,
            "n_kpts_above_005": 0,
            "n_kpts_above_030": 0,
            "n_kpts_above_050": 0,
            "mean_kpt_conf": 0.0,
            "min_kpt_conf": 0.0,
            "kpt_spread_px": 0.0,
            "detection_status": "none",
        }

        r = results[0]
        boxes = r.boxes
        kpts = r.keypoints

        if boxes is not None and len(boxes) > 0:
            # Find best detection by confidence
            confs = boxes.conf.cpu().numpy()
            best_idx = int(np.argmax(confs))
            best_conf = float(confs[best_idx])

            # Bbox in original pixel coordinates
            xyxy = boxes.xyxy.cpu().numpy()[best_idx]
            bw = xyxy[2] - xyxy[0]
            bh = xyxy[3] - xyxy[1]

            # Scale to 640px equivalent
            scale = 640.0 / max(vid_w, vid_h)
            bw_640 = bw * scale

            rec["n_detections"] = len(confs)
            rec["best_bbox_conf"] = round(best_conf, 4)
            rec["best_bbox_w_px"] = round(bw, 1)
            rec["best_bbox_h_px"] = round(bh, 1)
            rec["best_bbox_area_px"] = round(bw * bh, 0)
            rec["best_bbox_w_640"] = round(bw_640, 1)

            # Keypoint analysis
            if kpts is not None and len(kpts) > 0:
                kpt_data = kpts[best_idx]
                xy = kpt_data.xy.cpu().numpy().squeeze()   # (N, 2)
                kconf = kpt_data.conf.cpu().numpy().squeeze() if kpt_data.conf is not None else np.zeros(len(xy))

                n_total = len(xy)
                n_above_005 = int(np.sum(kconf > 0.05))
                n_above_030 = int(np.sum(kconf > 0.30))
                n_above_050 = int(np.sum(kconf > 0.50))

                rec["n_kpts_total"] = n_total
                rec["n_kpts_above_005"] = n_above_005
                rec["n_kpts_above_030"] = n_above_030
                rec["n_kpts_above_050"] = n_above_050

                if n_total > 0 and kconf.size > 0:
                    rec["mean_kpt_conf"] = round(float(np.mean(kconf)), 4)
                    rec["min_kpt_conf"] = round(float(np.min(kconf)), 4)

                # Keypoint spread
                valid_kpts = xy[kconf > 0.05] if n_above_005 >= 2 else xy
                if len(valid_kpts) >= 2:
                    diffs = valid_kpts[:, None, :] - valid_kpts[None, :, :]
                    dists = np.sqrt(np.sum(diffs**2, axis=2))
                    rec["kpt_spread_px"] = round(float(np.max(dists)), 1)

            # Classify detection status
            if best_conf >= 0.25 and rec["n_kpts_above_005"] >= 6:
                rec["detection_status"] = "good"
            elif best_conf >= 0.10:
                if rec["n_kpts_above_005"] >= 4:
                    rec["detection_status"] = "low_conf"
                else:
                    rec["detection_status"] = "no_kpts"
            elif best_conf >= 0.01:
                rec["detection_status"] = "very_low_conf"
            # else: stays "none"

        records.append(rec)

        # Save gap frames (where model struggles) for visual inspection
        t = frame_idx / fps
        is_gap_region = (2.0 <= t <= 7.0) or (14.5 <= t <= 16.0)
        if is_gap_region and frame_idx % 15 == 0:  # every 0.25s in gap
            # Annotate the frame with detection info
            annotated = frame.copy()
            status = rec["detection_status"]
            color = {"good": (0, 255, 0), "low_conf": (0, 255, 255),
                     "no_kpts": (0, 165, 255), "very_low_conf": (0, 0, 255),
                     "none": (128, 128, 128)}.get(status, (128, 128, 128))
            text = (f"F{frame_idx} t={t:.2f}s | {status} | "
                    f"conf={rec['best_bbox_conf']:.3f} | "
                    f"bbox={rec['best_bbox_w_px']:.0f}x{rec['best_bbox_h_px']:.0f} | "
                    f"kpts={rec['n_kpts_above_005']}/{rec['n_kpts_total']}")
            cv2.putText(annotated, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Draw bbox if detected
            if rec["n_detections"] > 0:
                xyxy_draw = boxes.xyxy.cpu().numpy()[best_idx].astype(int)
                cv2.rectangle(annotated,
                              (xyxy_draw[0], xyxy_draw[1]),
                              (xyxy_draw[2], xyxy_draw[3]),
                              color, 2)

            cv2.imwrite(str(gap_dir / f"frame_{frame_idx:06d}.jpg"), annotated)

        frame_idx += 1
        if frame_idx % 200 == 0:
            print(f"  Processed {frame_idx}/{total_frames}")

    cap.release()

    # ── Save CSV ──────────────────────────────────────────────
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for rec in records:
            w.writerow(rec)
    print(f"\n  Saved: {csv_path}")

    # ── Summary statistics ────────────────────────────────────
    _print_detection_summary(records, fps)

    # ── Plot ──────────────────────────────────────────────────
    _plot_detection_diagnostic(records, fps, output_dir)

    print(f"\n  Gap frames saved to: {gap_dir}")
    print(f"  Done. {frame_idx} frames processed.")
    return records


def _print_detection_summary(records, fps):
    """Print summary of detection statistics by time region."""

    regions = [
        ("0-2s (far)",    0.0,  2.0),
        ("2-5s (gap)",    2.0,  5.0),
        ("5-7s (gap)",    5.0,  7.0),
        ("7-9s (trans)",  7.0,  9.0),
        ("9-14s (mid)",   9.0, 14.0),
        ("14-16s (gap?)", 14.0, 16.0),
        ("16-24s (near)", 16.0, 24.0),
        ("24-27s (close)",24.0, 27.0),
    ]

    print("\n" + "=" * 90)
    print("  DETECTION SUMMARY BY TIME REGION")
    print("=" * 90)
    header = (f"  {'Region':<18s} | {'Frames':>6s} | {'Good':>5s} | "
              f"{'LowCf':>5s} | {'NoKpt':>5s} | {'VLow':>5s} | "
              f"{'None':>5s} | {'MedConf':>7s} | {'MedBbox':>8s}")
    print(header)
    print("  " + "-" * 86)

    for name, t_start, t_end in regions:
        f_start = int(t_start * fps)
        f_end = int(t_end * fps)
        region_recs = [r for r in records if f_start <= r["frame"] < f_end]

        if not region_recs:
            continue

        n = len(region_recs)
        n_good = sum(1 for r in region_recs if r["detection_status"] == "good")
        n_low  = sum(1 for r in region_recs if r["detection_status"] == "low_conf")
        n_nokp = sum(1 for r in region_recs if r["detection_status"] == "no_kpts")
        n_vlow = sum(1 for r in region_recs if r["detection_status"] == "very_low_conf")
        n_none = sum(1 for r in region_recs if r["detection_status"] == "none")

        confs = [r["best_bbox_conf"] for r in region_recs if r["best_bbox_conf"] > 0]
        bboxw = [r["best_bbox_w_px"] for r in region_recs if r["best_bbox_w_px"] > 0]

        med_conf = f"{np.median(confs):.3f}" if confs else "  ---"
        med_bbox = f"{np.median(bboxw):.0f}px" if bboxw else "  ---"

        print(f"  {name:<18s} | {n:>6d} | {n_good:>5d} | "
              f"{n_low:>5d} | {n_nokp:>5d} | {n_vlow:>5d} | "
              f"{n_none:>5d} | {med_conf:>7s} | {med_bbox:>8s}")

    print("=" * 90)

    # Key diagnostic insight
    gap_recs = [r for r in records
                if int(2.0 * fps) <= r["frame"] < int(7.0 * fps)]
    if gap_recs:
        any_det = sum(1 for r in gap_recs if r["best_bbox_conf"] > 0.01)
        any_kpt = sum(1 for r in gap_recs if r["n_kpts_above_005"] >= 4)
        total_gap = len(gap_recs)

        print(f"\n  DIAGNOSIS for 2-7s gap ({total_gap} frames):")
        if any_det == 0:
            print(f"    → Model produces NO detection at all (0/{total_gap})")
            print(f"    → This is a TRAINING DATA SCALE GAP.")
            print(f"    → The aircraft is invisible to the model at this range.")
        elif any_det > 0 and any_kpt < total_gap * 0.3:
            print(f"    → Model detects bbox ({any_det}/{total_gap} frames) "
                  f"but keypoints fail ({any_kpt}/{total_gap})")
            print(f"    → KEYPOINT HEAD fails at this scale, bbox head works.")
            print(f"    → Need more training data with keypoints at this scale.")
        else:
            print(f"    → {any_det}/{total_gap} detections, "
                  f"{any_kpt}/{total_gap} with keypoints")
            print(f"    → Issue may be confidence threshold or post-processing.")


def _plot_detection_diagnostic(records, fps, output_dir):
    """Generate diagnostic plots."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(records)
    t = np.array([r["frame"] / fps for r in records])
    conf = np.array([r["best_bbox_conf"] for r in records])
    bw = np.array([r["best_bbox_w_px"] for r in records])
    bw_640 = np.array([r["best_bbox_w_640"] for r in records])
    nk = np.array([r["n_kpts_above_005"] for r in records])

    fig, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True)

    # Panel 1: Bbox confidence
    ax = axes[0]
    colors = np.where(conf >= 0.25, 'green',
                      np.where(conf >= 0.10, 'orange',
                               np.where(conf > 0.01, 'red', 'gray')))
    ax.scatter(t, conf, c=colors, s=1, alpha=0.6)
    ax.axhline(0.25, color='green', ls='--', lw=0.8, alpha=0.5, label='Good (0.25)')
    ax.axhline(0.10, color='orange', ls='--', lw=0.8, alpha=0.5, label='Low (0.10)')
    # Shade gap regions
    for ts, te in [(2, 7), (14.5, 16)]:
        ax.axvspan(ts, te, alpha=0.1, color='red')
    ax.set_ylabel("Bbox confidence")
    ax.set_title("YOLO Detection Diagnostic — Bbox Confidence per Frame")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Panel 2: Bbox width at original resolution
    ax = axes[1]
    valid_bw = bw > 0
    ax.scatter(t[valid_bw], bw[valid_bw], c='steelblue', s=1, alpha=0.5)
    for ts, te in [(2, 7), (14.5, 16)]:
        ax.axvspan(ts, te, alpha=0.1, color='red')
    ax.set_ylabel("Bbox width (px)\nat original res")
    ax.set_title("Bounding Box Size Over Time (original 2560px)")
    ax.grid(True, alpha=0.2)

    # Panel 3: Bbox width at 640px inference scale
    ax = axes[2]
    valid_bw640 = bw_640 > 0
    ax.scatter(t[valid_bw640], bw_640[valid_bw640], c='darkorange', s=1, alpha=0.5)
    ax.axhline(10, color='red', ls='--', lw=1, alpha=0.7, label='10px (too small)')
    ax.axhline(32, color='blue', ls='--', lw=1, alpha=0.5, label='32px (P3 limit)')
    for ts, te in [(2, 7), (14.5, 16)]:
        ax.axvspan(ts, te, alpha=0.1, color='red')
    ax.set_ylabel("Bbox width (px)\nat 640px scale")
    ax.set_title("Bounding Box Size at Inference Resolution (640px) — RED=danger zone")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Panel 4: Keypoint count
    ax = axes[3]
    colors_kp = np.where(nk >= 6, 'green',
                         np.where(nk >= 4, 'orange',
                                  np.where(nk > 0, 'red', 'gray')))
    ax.scatter(t, nk, c=colors_kp, s=1, alpha=0.5)
    ax.axhline(6, color='green', ls='--', lw=0.8, alpha=0.5)
    for ts, te in [(2, 7), (14.5, 16)]:
        ax.axvspan(ts, te, alpha=0.1, color='red')
    ax.set_ylabel("Keypoints\n(conf>0.05)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Number of Keypoints Detected per Frame")
    ax.set_yticks(range(0, 9))
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plot_path = output_dir / "detection_diagnostic.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {plot_path}")


# ═══════════════════════════════════════════════════════════════
# TOOL 2: Training Data Bbox Distribution Analyzer
# ═══════════════════════════════════════════════════════════════
def analyze_training_distribution(label_dir, img_w=2560, img_h=1440,
                                   output_dir="./diagnostic_output",
                                   num_keypoints=8):
    """
    Parse all YOLO-format label files and analyse bounding box
    size distribution.

    YOLO label format (pose):
        class cx cy w h  kp1_x kp1_y kp1_v  kp2_x kp2_y kp2_v ...
        All coordinates normalised to [0, 1].

    This tool reveals whether your training data has a "scale gap"
    in the 35-80px bounding box range that corresponds to the
    2-7s detection failure.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("=" * 65)
    print("  TOOL 2: Training Data Bbox Distribution Analysis")
    print("=" * 65)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_dir = Path(label_dir)
    label_files = sorted(label_dir.glob("*.txt"))
    print(f"  Found {len(label_files)} label files in {label_dir}")

    if not label_files:
        print("  [ERROR] No .txt files found!")
        return

    bbox_widths_px = []     # in original image pixels
    bbox_heights_px = []
    bbox_areas_px = []
    bbox_widths_640 = []    # at 640px inference scale
    kpt_counts = []         # visible keypoints per annotation
    aspect_ratios = []
    file_names = []

    scale_to_640 = 640.0 / max(img_w, img_h)

    for lf in label_files:
        with open(lf) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                # Parse bbox (normalised)
                cx, cy, w, h = map(float, parts[1:5])

                # Convert to pixel dimensions
                w_px = w * img_w
                h_px = h * img_h
                w_640 = w_px * scale_to_640

                bbox_widths_px.append(w_px)
                bbox_heights_px.append(h_px)
                bbox_areas_px.append(w_px * h_px)
                bbox_widths_640.append(w_640)
                aspect_ratios.append(w_px / max(h_px, 1e-6))
                file_names.append(lf.name)

                # Count visible keypoints
                kp_start = 5
                n_visible = 0
                for k in range(num_keypoints):
                    idx = kp_start + k * 3
                    if idx + 2 < len(parts):
                        kx, ky, kv = float(parts[idx]), float(parts[idx+1]), float(parts[idx+2])
                        if kv > 0 and (kx > 0 or ky > 0):
                            n_visible += 1
                kpt_counts.append(n_visible)

    bbox_widths_px = np.array(bbox_widths_px)
    bbox_widths_640 = np.array(bbox_widths_640)
    bbox_areas_px = np.array(bbox_areas_px)
    aspect_ratios = np.array(aspect_ratios)
    kpt_counts = np.array(kpt_counts)

    print(f"  Total annotations: {len(bbox_widths_px)}")
    print(f"  Bbox width range: {bbox_widths_px.min():.0f} - "
          f"{bbox_widths_px.max():.0f} px (original)")
    print(f"  Bbox width range: {bbox_widths_640.min():.0f} - "
          f"{bbox_widths_640.max():.0f} px (at 640px scale)")

    # ── Compute scale distribution ────────────────────────────
    # Define bins matching the approach phases
    bins_px = [0, 20, 40, 60, 80, 100, 150, 200, 300, 500, 1000, 2560]
    bins_640 = [b * scale_to_640 for b in bins_px]

    hist_px, _ = np.histogram(bbox_widths_px, bins=bins_px)
    hist_640, _ = np.histogram(bbox_widths_640, bins=bins_640)

    print(f"\n  Bbox width distribution (original pixels):")
    print(f"  {'Range':<16s} | {'Count':>6s} | {'%':>6s} | {'Bar'}")
    print("  " + "-" * 60)
    for i in range(len(hist_px)):
        pct = 100.0 * hist_px[i] / max(len(bbox_widths_px), 1)
        bar = "█" * int(pct * 2)
        # Highlight the suspected gap region
        gap_marker = " ◄ GAP?" if bins_px[i] >= 30 and bins_px[i+1] <= 80 else ""
        print(f"  {bins_px[i]:>4d}-{bins_px[i+1]:<5d}px  | "
              f"{hist_px[i]:>6d} | {pct:>5.1f}% | {bar}{gap_marker}")

    # ── Expected bbox size for the 2-7s gap region ────────────
    # At 2-7s: aircraft is ~800-500m away
    # A320 wingspan 35.8m, camera fx≈2100 (at 2560px)
    # Angular size = 35.8 / distance_m * fx
    # At 800m: 35.8/800 * 2100 ≈ 94px → at 640: ~23px
    # At 500m: 35.8/500 * 2100 ≈ 150px → at 640: ~38px
    print(f"\n  Expected aircraft bbox width in the 2-7s gap:")
    print(f"    At ~800m: ~94px original, ~{94*scale_to_640:.0f}px at 640")
    print(f"    At ~500m: ~150px original, ~{150*scale_to_640:.0f}px at 640")
    n_in_gap = np.sum((bbox_widths_px >= 60) & (bbox_widths_px <= 200))
    pct_in_gap = 100.0 * n_in_gap / max(len(bbox_widths_px), 1)
    print(f"    Training samples in 60-200px range: {n_in_gap} ({pct_in_gap:.1f}%)")

    if pct_in_gap < 15:
        print(f"    ⚠️  SEVERELY UNDERREPRESENTED — this is likely the cause!")
    elif pct_in_gap < 30:
        print(f"    ⚠️  Possibly underrepresented — consider augmentation.")
    else:
        print(f"    ✓  Reasonably covered. Issue may be elsewhere.")

    # ── Plot ──────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Bbox width histogram (original px)
    ax = axes[0, 0]
    ax.hist(bbox_widths_px, bins=80, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvspan(60, 200, alpha=0.15, color='red', label='Expected gap range (60-200px)')
    ax.set_xlabel("Bbox width (px) — original resolution")
    ax.set_ylabel("Count")
    ax.set_title("Training Data: Bounding Box Width Distribution")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 2. Bbox width histogram (640px scale)
    ax = axes[0, 1]
    ax.hist(bbox_widths_640, bins=80, color='darkorange', alpha=0.7, edgecolor='white')
    ax.axvline(10, color='red', ls='--', lw=1.5, label='10px (detection limit)')
    ax.axvline(32, color='blue', ls='--', lw=1, label='32px (P3/P4 boundary)')
    ax.axvspan(10, 50, alpha=0.15, color='red', label='Danger zone at 640')
    ax.set_xlabel("Bbox width (px) — at 640px inference scale")
    ax.set_ylabel("Count")
    ax.set_title("Bbox Width at Inference Resolution (640px)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # 3. Aspect ratio distribution
    ax = axes[1, 0]
    ax.hist(aspect_ratios, bins=50, color='seagreen', alpha=0.7, edgecolor='white')
    ax.set_xlabel("Aspect ratio (width / height)")
    ax.set_ylabel("Count")
    ax.set_title("Bbox Aspect Ratio Distribution")
    ax.grid(True, alpha=0.2)

    # 4. Keypoint visibility vs bbox size
    ax = axes[1, 1]
    scatter = ax.scatter(bbox_widths_px, kpt_counts, c=kpt_counts,
                         cmap='RdYlGn', s=8, alpha=0.5, vmin=0, vmax=8)
    ax.axvspan(60, 200, alpha=0.1, color='red')
    ax.set_xlabel("Bbox width (px)")
    ax.set_ylabel("Visible keypoints")
    ax.set_title("Keypoint Visibility vs Aircraft Size")
    ax.set_yticks(range(0, 9))
    plt.colorbar(scatter, ax=ax, label='N keypoints')
    ax.grid(True, alpha=0.2)

    plt.suptitle("YOLO Training Data Distribution Analysis",
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plot_path = output_dir / "training_distribution.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Plot saved: {plot_path}")

    # ── Save detailed CSV ─────────────────────────────────────
    csv_path = output_dir / "training_bbox_analysis.csv"
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["file", "bbox_w_px", "bbox_h_px", "bbox_w_640",
                     "area_px", "aspect_ratio", "n_visible_kpts"])
        for i in range(len(bbox_widths_px)):
            w.writerow([file_names[i], f"{bbox_widths_px[i]:.1f}",
                        f"{bbox_heights_px[i]:.1f}", f"{bbox_widths_640[i]:.1f}",
                        f"{bbox_areas_px[i]:.0f}", f"{aspect_ratios[i]:.3f}",
                        kpt_counts[i]])
    print(f"  CSV saved: {csv_path}")


# ═══════════════════════════════════════════════════════════════
# TOOL 3: Multi-Scale Inference Comparison
# ═══════════════════════════════════════════════════════════════
def compare_inference_scales(video_path, model_path, output_dir,
                              scales=(640, 1280, 1920),
                              fps=60.0, sample_every=5):
    """
    Run YOLO at multiple inference resolutions and compare
    detection rates, especially in the 2-7s gap region.

    If increasing resolution fixes the gap, the problem is that
    the aircraft is too small at 640px — and the fix is to train
    or infer at higher resolution.

    sample_every: process every Nth frame (saves time).
    """
    from ultralytics import YOLO

    print("=" * 65)
    print("  TOOL 3: Multi-Scale Inference Comparison")
    print("=" * 65)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)

    results_by_scale = {}

    for imgsz in scales:
        print(f"\n  ── Running at imgsz={imgsz} ──")
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        detections = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every != 0:
                frame_idx += 1
                continue

            results = model.predict(frame, verbose=False,
                                     conf=0.001, imgsz=imgsz)
            r = results[0]

            det_info = {
                "frame": frame_idx,
                "time_s": frame_idx / fps,
                "detected": False,
                "bbox_conf": 0.0,
                "n_kpts": 0,
                "bbox_w": 0.0,
            }

            if r.boxes is not None and len(r.boxes) > 0:
                best_conf = float(r.boxes.conf.cpu().numpy().max())
                best_idx = int(r.boxes.conf.cpu().numpy().argmax())
                xyxy = r.boxes.xyxy.cpu().numpy()[best_idx]
                bw = xyxy[2] - xyxy[0]

                det_info["bbox_conf"] = best_conf
                det_info["bbox_w"] = bw
                det_info["detected"] = best_conf >= 0.15

                if (r.keypoints is not None and len(r.keypoints) > 0
                        and r.keypoints[best_idx].conf is not None):
                    kconf = r.keypoints[best_idx].conf.cpu().numpy().squeeze()
                    det_info["n_kpts"] = int(np.sum(kconf > 0.05))

            detections.append(det_info)
            frame_idx += 1

            if len(detections) % 100 == 0:
                print(f"    {len(detections)} frames processed...")

        cap.release()
        results_by_scale[imgsz] = detections

    # ── Comparison table ──────────────────────────────────────
    regions = [
        ("0-2s",  0.0,  2.0),
        ("2-7s",  2.0,  7.0),
        ("7-14s", 7.0, 14.0),
        ("14-16s",14.0, 16.0),
        ("16-26s",16.0, 26.0),
    ]

    print("\n" + "=" * 80)
    print("  DETECTION RATE COMPARISON BY RESOLUTION")
    print("=" * 80)

    header = f"  {'Region':<10s}"
    for s in scales:
        header += f" | {s:>5d}px"
    print(header)
    print("  " + "-" * (10 + len(scales) * 10))

    for name, ts, te in regions:
        row = f"  {name:<10s}"
        for s in scales:
            dets = results_by_scale[s]
            region_dets = [d for d in dets if ts <= d["time_s"] < te]
            if region_dets:
                det_rate = sum(1 for d in region_dets if d["detected"]) / len(region_dets)
                row += f" | {det_rate:>5.0%}  "
            else:
                row += f" |   ---  "
        print(row)

    print("=" * 80)

    # ── Plot ──────────────────────────────────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(scales), 1, figsize=(16, 4 * len(scales)),
                              sharex=True)
    if len(scales) == 1:
        axes = [axes]

    for ax, s in zip(axes, scales):
        dets = results_by_scale[s]
        t_arr = np.array([d["time_s"] for d in dets])
        conf_arr = np.array([d["bbox_conf"] for d in dets])
        colors = np.where(conf_arr >= 0.25, 'green',
                          np.where(conf_arr >= 0.10, 'orange', 'red'))
        ax.scatter(t_arr, conf_arr, c=colors, s=4, alpha=0.6)
        ax.axhline(0.25, color='green', ls='--', lw=0.8, alpha=0.4)
        for ts, te in [(2, 7), (14.5, 16)]:
            ax.axvspan(ts, te, alpha=0.1, color='red')
        ax.set_ylabel(f"Conf @ {s}px")
        ax.set_title(f"Detection confidence at imgsz={s}")
        ax.grid(True, alpha=0.2)
        ax.set_ylim(-0.02, 1.02)

    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Multi-Scale Inference Comparison", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plot_path = output_dir / "scale_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Plot saved: {plot_path}")


# ═══════════════════════════════════════════════════════════════
# TOOL 4: Gap-Region Frame Extractor for Re-annotation
# ═══════════════════════════════════════════════════════════════
def extract_gap_frames(video_path, model_path, output_dir,
                        gap_regions=((2.0, 7.0), (14.0, 16.0)),
                        extract_interval_s=0.2,
                        imgsz=640, fps=60.0):
    """
    Extract frames from the detection gap regions so you can
    annotate them and add them back to your mixed training set.

    Your training data is a shuffled mix from multiple videos,
    so there may be a scale range that simply wasn't captured.
    This tool extracts clean frames from the gap regions of your
    TEST video at the specific scales where detection fails.

    Output:
      gap_frames_clean/     → clean frames for keypoint annotation
      gap_frames_annotated/ → reference frames showing current YOLO output

    After annotation, add these to your training set and retrain.
    """
    from ultralytics import YOLO

    print("=" * 65)
    print("  TOOL 4: Gap-Region Frame Extractor")
    print("=" * 65)

    output_dir = Path(output_dir)
    clean_dir = output_dir / "gap_frames_clean"
    annot_dir = output_dir / "gap_frames_annotated"
    clean_dir.mkdir(parents=True, exist_ok=True)
    annot_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open video: {video_path}")
        return

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  Video: {vid_w}x{vid_h}, {total_frames} frames, {fps} fps")
    print(f"  Gap regions: {gap_regions}")
    print(f"  Extract interval: {extract_interval_s}s")

    interval_frames = int(extract_interval_s * fps)
    extract_frames = set()
    for t_start, t_end in gap_regions:
        f_start = int(t_start * fps)
        f_end = min(int(t_end * fps), total_frames)
        for f in range(f_start, f_end, interval_frames):
            extract_frames.add(f)

    print(f"  Gap frames to extract: {len(extract_frames)}")

    # Also extract some frames from good-detection regions for comparison
    good_regions = ((9.0, 14.0), (16.0, 22.0))
    comparison_frames = set()
    for t_start, t_end in good_regions:
        f_start = int(t_start * fps)
        f_end = min(int(t_end * fps), total_frames)
        for f in range(f_start, f_end, interval_frames * 5):
            comparison_frames.add(f)

    all_target = extract_frames | comparison_frames
    extracted_count = 0
    gap_extracted = 0
    bbox_sizes = {"gap": [], "good": []}

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx not in all_target:
            frame_idx += 1
            continue

        is_gap = frame_idx in extract_frames
        region_label = "gap" if is_gap else "good"
        t = frame_idx / fps

        # Run YOLO to show current detection status
        results = model.predict(frame, verbose=False,
                                 conf=0.001, imgsz=imgsz)
        r = results[0]

        annotated = frame.copy()
        det_text = f"F{frame_idx} t={t:.2f}s "

        if r.boxes is not None and len(r.boxes) > 0:
            best_idx = int(r.boxes.conf.cpu().numpy().argmax())
            best_conf = float(r.boxes.conf.cpu().numpy()[best_idx])
            xyxy = r.boxes.xyxy.cpu().numpy()[best_idx]
            bw = xyxy[2] - xyxy[0]
            bh = xyxy[3] - xyxy[1]
            bbox_sizes[region_label].append(bw)

            det_text += f"conf={best_conf:.3f} bbox={bw:.0f}x{bh:.0f}"
            color = (0, 255, 0) if best_conf >= 0.25 else (0, 165, 255)

            cv2.rectangle(annotated,
                          (int(xyxy[0]), int(xyxy[1])),
                          (int(xyxy[2]), int(xyxy[3])), color, 2)

            if (r.keypoints is not None and len(r.keypoints) > 0
                    and r.keypoints[best_idx].conf is not None):
                kxy = r.keypoints[best_idx].xy.cpu().numpy().squeeze()
                kconf = r.keypoints[best_idx].conf.cpu().numpy().squeeze()
                for ki in range(len(kxy)):
                    if kconf[ki] > 0.05:
                        px, py = int(kxy[ki, 0]), int(kxy[ki, 1])
                        cv2.circle(annotated, (px, py), 4, (0, 0, 255), -1)
        else:
            det_text += "NO DETECTION"
            color = (0, 0, 255)

        cv2.putText(annotated, det_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Save clean frame (for annotation) — gap only
        if is_gap:
            cv2.imwrite(str(clean_dir / f"frame_{frame_idx:06d}.jpg"), frame)
            gap_extracted += 1

        # Save annotated reference
        cv2.imwrite(str(annot_dir / f"{region_label}_{frame_idx:06d}.jpg"),
                    annotated)
        extracted_count += 1
        frame_idx += 1

    cap.release()

    print(f"\n  Results:")
    print(f"    Gap frames saved (clean, for annotation): {gap_extracted}")
    print(f"    Reference frames saved (annotated): {extracted_count}")
    print(f"    Clean frames: {clean_dir}")
    print(f"    Annotated frames: {annot_dir}")

    if bbox_sizes["gap"]:
        gap_bw = np.array(bbox_sizes["gap"])
        scale = 640.0 / max(vid_w, vid_h)
        print(f"\n  Gap-region aircraft bbox width:")
        print(f"    Original: {np.median(gap_bw):.0f}px "
              f"(range {gap_bw.min():.0f}-{gap_bw.max():.0f})")
        print(f"    At 640px:  {np.median(gap_bw)*scale:.0f}px")

    print(f"\n  NEXT STEPS:")
    print(f"    1. Open clean frames in your labeling tool")
    print(f"    2. Annotate the 8 keypoints on each frame")
    print(f"    3. Add frames + labels to your training set")
    print(f"    4. Retrain the model")


# ═══════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════

# ┌──────────────────────────────────────────────────────────────┐
# │  QUICK-RUN CONFIGURATION                                    │
# │  Set your paths here, then just run:                        │
# │    python yolo_diagnostic.py                                │
# │  It will run all 3 tools sequentially.                      │
# │  Or run a single tool:                                      │
# │    python yolo_diagnostic.py --tool 1                       │
# └──────────────────────────────────────────────────────────────┘
QUICK_RUN_CONFIG = {
    "video":  r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi",
    "model":  r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-04-08_16-05-26AAA_LightDFF__GCNPosefull\weights\best.pt",
    "labels": r"",  # Your TRAINING labels folder (the mixed, shuffled set).
                     # Example: r"F:\...\datasets\Tracy\labels\train"
                     # This does NOT need to match the test video — Tool 2
                     # analyses the global scale distribution of ALL your
                     # 674 training images regardless of which video they
                     # came from. Leave empty to skip Tool 2.
    "output": r"C:\Users\Tracy\Desktop\output_diagnostic",
    "img_w":  2560,
    "img_h":  1440,
    "imgsz":  1280,
    "fps":    60.0,
}


def main():
    parser = argparse.ArgumentParser(
        description="YOLO Detection Gap Diagnostic Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Tools:
  1  Per-frame raw YOLO output diagnostic    (needs --video, --model)
  2  Training data bbox size distribution    (needs --labels)
  3  Multi-scale inference comparison        (needs --video, --model)
  4  Gap-region frame extractor for labeling (needs --video, --model)
  0  Run tools 1, 3, 4 automatically (skips 2 if --labels not set)

Examples:
  python yolo_diagnostic.py                  # Run tools 1, 3, 4
  python yolo_diagnostic.py --tool 1         # Tool 1 only
  python yolo_diagnostic.py --tool 4         # Extract gap frames
  python yolo_diagnostic.py --tool 2 --labels "F:\\...\\labels\\train"
        """)

    parser.add_argument("--tool", type=int, default=3, choices=[0, 1, 2, 3, 4],
                        help="Which tool to run: 1/2/3/4, or 0=run 1,3,4 (default: 0)")

    parser.add_argument("--video", type=str,
                        default=QUICK_RUN_CONFIG["video"],
                        help="Path to video file (tool 1, 3, 4)")

    parser.add_argument("--model", type=str,
                        default=QUICK_RUN_CONFIG["model"],
                        help="Path to YOLO .pt weights (tool 1, 3, 4)")

    parser.add_argument("--labels", type=str,
                        default=QUICK_RUN_CONFIG["labels"],
                        help="Path to YOLO label directory (tool 2 only)")

    parser.add_argument("--img-size", type=int, nargs=2,
                        default=[QUICK_RUN_CONFIG["img_w"], QUICK_RUN_CONFIG["img_h"]],
                        help="Original image W H (default: 2560 1440)")

    parser.add_argument("--output", type=str,
                        default=QUICK_RUN_CONFIG["output"],
                        help="Output directory for results")

    parser.add_argument("--imgsz", type=int,
                        default=QUICK_RUN_CONFIG["imgsz"],
                        help="YOLO inference size in pixels (default: 640)")

    parser.add_argument("--fps", type=float,
                        default=QUICK_RUN_CONFIG["fps"],
                        help="Video frame rate (default: 60.0)")

    args = parser.parse_args()

    # Print resolved config
    print("\n" + "=" * 65)
    print("  YOLO Detection Gap Diagnostic Toolkit")
    print("=" * 65)
    print(f"  Video:  {args.video}")
    print(f"  Model:  {args.model}")
    print(f"  Labels: {args.labels or '(not set — Tool 2 will be skipped)'}")
    print(f"  Output: {args.output}")
    print(f"  ImgSz:  {args.imgsz}px")
    print(f"  FPS:    {args.fps}")
    print("=" * 65)

    # tool=0 runs 1, 3, 4 (skips 2 unless labels provided)
    if args.tool == 0:
        tools_to_run = [1, 2, 3, 4] if args.labels else [1, 3, 4]
    else:
        tools_to_run = [args.tool]

    def _check_video_model():
        if not args.video or not args.model:
            return False, "requires --video and --model"
        if not Path(args.video).exists():
            return False, f"Video not found: {args.video}"
        if not Path(args.model).exists():
            return False, f"Model not found: {args.model}"
        return True, ""

    for tool_id in tools_to_run:

        if tool_id == 1:
            ok, msg = _check_video_model()
            if not ok:
                print(f"\n  [SKIP] Tool 1: {msg}")
                continue
            diagnose_video_detections(
                args.video, args.model, args.output,
                imgsz=args.imgsz, fps=args.fps)

        elif tool_id == 2:
            if not args.labels:
                print("\n  [SKIP] Tool 2: --labels not set.")
                print("         This is your TRAINING labels folder (the mixed set).")
                print("         It does NOT need to match the test video.")
                continue
            if not Path(args.labels).exists():
                print(f"\n  [SKIP] Tool 2: Labels dir not found: {args.labels}")
                continue
            analyze_training_distribution(
                args.labels,
                img_w=args.img_size[0], img_h=args.img_size[1],
                output_dir=args.output)

        elif tool_id == 3:
            ok, msg = _check_video_model()
            if not ok:
                print(f"\n  [SKIP] Tool 3: {msg}")
                continue
            compare_inference_scales(
                args.video, args.model, args.output, fps=args.fps)

        elif tool_id == 4:
            ok, msg = _check_video_model()
            if not ok:
                print(f"\n  [SKIP] Tool 4: {msg}")
                continue
            extract_gap_frames(
                args.video, args.model, args.output,
                imgsz=args.imgsz, fps=args.fps)

    print("\n  All done.")


if __name__ == "__main__":
    main()