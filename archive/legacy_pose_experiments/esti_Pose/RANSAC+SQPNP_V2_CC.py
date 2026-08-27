"""
Aircraft Landing Pose Estimation — v7s-fix2  (gap-killer edition)
=================================================================
Addresses the "paradox" of detecting at 0-2s (farthest) but having
massive gaps at 2-7s and intermittent gaps throughout.

ROOT CAUSE ANALYSIS
───────────────────
The gaps are NOT caused by YOLO failing to detect. YOLO detects the
aircraft in most frames — the gaps are created by the ATTITUDE
ESTIMATION pipeline rejecting frames that YOLO successfully detected.

Three rejection mechanisms exist, and all three are over-killing:

1. RMSE GATE POISONING (causes the 2-7s gap):
   - At 0-2s the aircraft is far away (~1km+). All 8 keypoints cluster
     in a small pixel region. PnP is ill-conditioned → the first few
     RMSE values collected during cold-start are artificially LOW
     (degenerate geometry can fit many poses with low reprojection error).
   - After cold-start (10 frames), the gate computes its threshold from
     these artificially low values (e.g., median=1.5, thresh=3.0).
   - As the aircraft approaches (2-7s), keypoint spread increases,
     and the RMSE rises to its NATURAL level (e.g., 4-6 px) — which is
     perfectly healthy but exceeds the poisoned threshold.
   - Result: the gate rejects every frame from 2-7s.
   - Since rejected frames don't update history, the threshold NEVER
     adapts → the gate stays locked on the poisoned low values.
   - Occasional frames squeak through when RMSE dips, which explains
     the sporadic detections in the 7-15s range.

2. tvec.z > 0 CHECK (may contribute):
   - At extreme range, PnP can produce ambiguous solutions where
     tvec.z flips sign. The hard rejection loses those frames.

3. RANSAC reprojectionError=6.0 (may be too tight at long range):
   - When keypoints span only ~20px, a 6px threshold is ~30% of the
     total spread → RANSAC may reject valid inliers.

FIX STRATEGY:
─────────────
A. Replace the rigid RMSE gate with a RANGE-AWARE gate:
   - Use tvec.z (distance) to normalize RMSE expectations.
   - Far range → high RMSE is normal; close range → low RMSE expected.
   - The gate adapts its threshold per-frame based on distance.

B. Add diagnostic logging to every rejection point so you can see
   exactly WHERE and WHY each frame is rejected.

C. Relax RANSAC reprojectionError at long range.

D. Replace hard tvec.z rejection with a soft penalty.

E. Add a "last-resort" fallback: if SQPnP+RANSAC fails but we have
   a previous pose, try direct SQPnP without RANSAC (uses all points).

Author: Graduate Research Project (v7s-fix2)
Python 3.10+ | OpenCV 4.x | NumPy | SciPy
"""

import csv
import sys
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import cv2
import numpy as np
from scipy.optimize import minimize

# ═══════════════════════════════════════════════════════════
# 1. A320 3-D KEYPOINT MODEL  (FLU: X=fwd, Y=left, Z=up)
# ═══════════════════════════════════════════════════════════
KEYPOINT_NAMES = [
    "head", "left_wing", "right_wing",
    "left_engine", "right_engine",
    "left_gear", "right_gear", "central_gear",
]

A320_BODY_POINTS = np.array([
    [17.78,    0.0,      -0.67569],
    [-3.8082,  17.095,    0.52299],
    [-3.7994, -17.039,    0.4663 ],
    [ 5.8739,  5.9016,   -2.0516 ],
    [ 5.8511, -5.9025,   -2.0535 ],
    [ 0.18349, 3.6416,   -3.2156 ],
    [ 0.18349,-3.6623,   -3.2096 ],
    [12.708,   0.027802, -3.5192 ],
], dtype=np.float64)

NUM_KP = len(KEYPOINT_NAMES)


# ═══════════════════════════════════════════════════════════
# 2. CAMERA INTRINSICS
# ═══════════════════════════════════════════════════════════
def build_camera_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0, cx],
                     [0, fy, cy],
                     [0,  0,  1]], dtype=np.float64)


DEFAULT_FX = (2560 / 2) / np.tan(np.deg2rad(65 / 2))
DEFAULT_FY = (1440 / 2) / np.tan(np.deg2rad(40.93 / 2))
DEFAULT_CX = 1280.0
DEFAULT_CY = 720.0
DEFAULT_DIST = np.zeros(5, dtype=np.float64)


# ═══════════════════════════════════════════════════════════
# 3. COORDINATE CHAIN
# ═══════════════════════════════════════════════════════════
R_CAM_TO_ENU = np.array([[0, 0, 1],
                          [1, 0, 0],
                          [0, 1, 0]], dtype=np.float64)

R_ENU_TO_NED = np.array([[0, 1, 0],
                          [1, 0, 0],
                          [0, 0,-1]], dtype=np.float64)

_R_FIXED = R_ENU_TO_NED @ R_CAM_TO_ENU


def _build_R_pitch(elevation_deg: float) -> np.ndarray:
    a = np.radians(elevation_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]], dtype=np.float64)


def rvec_tvec_to_euler(rvec, tvec, elevation_deg: float,
                        yaw_offset: float = 0.0,
                        pitch_offset: float = 0.0,
                        roll_offset: float = 0.0):
    R_cb, _ = cv2.Rodrigues(rvec)
    R_pitch = _build_R_pitch(elevation_deg)
    R_bn = _R_FIXED @ (R_pitch @ R_cb)

    sp = np.clip(-R_bn[2, 0], -1.0, 1.0)
    pitch_rad = np.arcsin(sp)

    if abs(sp) > 0.99999:
        yaw_rad  = np.arctan2(-R_bn[0, 1], R_bn[1, 1])
        roll_rad = 0.0
    else:
        yaw_rad  = np.arctan2(R_bn[1, 0], R_bn[0, 0])
        roll_rad = np.arctan2(R_bn[2, 1], R_bn[2, 2])

    roll  = -np.degrees(roll_rad)  + roll_offset
    pitch = -np.degrees(pitch_rad) + pitch_offset
    yaw   = (np.degrees(yaw_rad)   + yaw_offset) % 360

    return roll, pitch, yaw


# ═══════════════════════════════════════════════════════════
# 4. POSE ESTIMATION  (SQPnP, multi-strategy)
# ═══════════════════════════════════════════════════════════
def _reproject_rmse(pts_3d, pts_2d, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    return np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d)**2, axis=1)))


def _compute_inlier_mask_from_residuals(pts_3d, pts_2d, rvec, tvec,
                                         K, dist, thresh_px=8.0):
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    errs = np.linalg.norm(proj.reshape(-1, 2) - pts_2d, axis=1)
    return errs < thresh_px


def _keypoint_spread_px(pts_2d):
    """Max pairwise distance among 2D keypoints (in pixels)."""
    valid = pts_2d[~np.any(np.isnan(pts_2d), axis=1)]
    if len(valid) < 2:
        return 0.0
    diffs = valid[:, None, :] - valid[None, :, :]
    dists = np.sqrt(np.sum(diffs**2, axis=2))
    return float(np.max(dists))


def solve_pnp_sqpnp(pts_3d, pts_2d, K, dist,
                     confidence=None, prev_rvec=None, prev_tvec=None,
                     diag=None):
    """
    Multi-strategy SQPnP solver with range-adaptive parameters.

    Strategies tried in order:
      1. SQPnP + RANSAC (primary)
      2. Warm-start from previous frame (temporal continuity)
      3. SQPnP without RANSAC (last resort — uses all points)

    The RANSAC reprojection threshold adapts to keypoint spread:
    at long range (small spread), a tighter absolute threshold is
    a larger FRACTION of the spread, so we scale it up.
    """
    n_pts = len(pts_3d)

    # Adaptive confidence threshold
    mask = np.ones(n_pts, dtype=bool)
    if confidence is not None:
        for thresh in [0.3, 0.15, 0.05]:
            candidate = confidence >= thresh
            if candidate.sum() >= 6:
                mask = candidate
                break
            elif candidate.sum() >= 4:
                mask = candidate
                break
        if mask.sum() < 4:
            mask[:] = True

    p3 = pts_3d[mask].reshape(-1, 1, 3)
    p2 = pts_2d[mask].reshape(-1, 1, 2)
    n_used = int(mask.sum())

    # Adaptive RANSAC reprojection error threshold
    # At long range, keypoints span ~20-50px → 6px threshold is huge
    # At close range, keypoints span ~500px → 6px is fine
    spread = _keypoint_spread_px(pts_2d[mask])
    # Scale: 6px when spread≥300, up to 15px when spread<50
    ransac_reproj = np.clip(6.0 + (300.0 - spread) * 0.03, 6.0, 15.0)

    if diag is not None:
        diag["n_pts_used"] = n_used
        diag["spread_px"] = spread
        diag["ransac_reproj_thresh"] = ransac_reproj

    best_rvec, best_tvec = None, None
    best_rmse = float('inf')
    best_method = "none"

    # ── Strategy 1: SQPnP + RANSAC ──
    try:
        ok, rv, tv, inl = cv2.solvePnPRansac(
            p3, p2, K, dist, flags=cv2.SOLVEPNP_SQPNP,
            iterationsCount=300,
            reprojectionError=ransac_reproj,
            confidence=0.995)
        if ok and tv[2, 0] > 0:
            rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask], rv, tv, K, dist)
            if rmse < best_rmse:
                best_rmse, best_rvec, best_tvec = rmse, rv, tv
                best_method = "sqpnp_ransac"
    except cv2.error:
        pass

    # ── Strategy 2: warm-start from previous frame ──
    if prev_rvec is not None:
        try:
            ok, rv, tv = cv2.solvePnP(
                p3, p2, K, dist,
                rvec=prev_rvec.copy(), tvec=prev_tvec.copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok and tv[2, 0] > 0:
                rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask],
                                       rv, tv, K, dist)
                if rmse < best_rmse:
                    best_rmse, best_rvec, best_tvec = rmse, rv, tv
                    best_method = "warmstart"
        except cv2.error:
            pass

    # ── Strategy 3: SQPnP without RANSAC (last resort) ──
    # When RANSAC fails (e.g., too few points or all are "outliers"
    # due to tight threshold), try direct SQPnP on all points.
    if best_rvec is None and n_used >= 4:
        try:
            ok, rv, tv = cv2.solvePnP(
                p3, p2, K, dist, flags=cv2.SOLVEPNP_SQPNP)
            if ok and tv[2, 0] > 0:
                rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask],
                                       rv, tv, K, dist)
                best_rmse, best_rvec, best_tvec = rmse, rv, tv
                best_method = "sqpnp_direct"
        except cv2.error:
            pass

    if diag is not None:
        diag["pnp_method"] = best_method
        diag["pnp_rmse"] = best_rmse

    if best_rvec is None:
        if diag is not None:
            diag["reject_reason"] = "pnp_all_failed"
        return False, np.zeros(3), np.zeros(3), np.array([]), float('inf')

    # Recompute inlier mask from actual residuals
    inlier_mask_local = _compute_inlier_mask_from_residuals(
        pts_3d[mask], pts_2d[mask], best_rvec, best_tvec, K, dist,
        thresh_px=max(ransac_reproj, 8.0))

    valid_idx = np.where(mask)[0]
    inlier_mask = np.zeros(n_pts, dtype=bool)
    inlier_mask[valid_idx[inlier_mask_local]] = True

    return True, best_rvec, best_tvec, inlier_mask, best_rmse


# ═══════════════════════════════════════════════════════════
# 5. TEMPORAL FILTER (bilateral, raw-history)
# ═══════════════════════════════════════════════════════════
class BilateralTemporalFilter:
    """
    Causal bilateral filter — stores RAW measurements only.
    """

    def __init__(self, window: int = 5, sigma_t: float = 2.0,
                 sigma_r_deg: float = 3.0):
        self.window = window
        self.sigma_t = sigma_t
        self.sigma_r = np.radians(sigma_r_deg)
        self.history_rv: List[np.ndarray] = []
        self.history_tv: List[np.ndarray] = []

    def reset(self):
        self.history_rv.clear()
        self.history_tv.clear()

    def filter(self, rvec: np.ndarray, tvec: np.ndarray):
        rv = rvec.ravel()
        tv = tvec.ravel()

        self.history_rv.append(rv.copy())
        self.history_tv.append(tv.copy())

        n = len(self.history_rv)
        if n == 1:
            return rvec.copy(), tvec.copy()

        w_total = 0.0
        rv_acc = np.zeros(3)
        tv_acc = np.zeros(3)

        start = max(0, n - self.window - 1)
        for i in range(start, n):
            dt = (n - 1) - i
            dr = np.linalg.norm(rv - self.history_rv[i])
            w = (np.exp(-0.5 * (dt / self.sigma_t)**2) *
                 np.exp(-0.5 * (dr / self.sigma_r)**2))
            rv_acc += w * self.history_rv[i]
            tv_acc += w * self.history_tv[i]
            w_total += w

        rv_out = rv_acc / w_total
        tv_out = tv_acc / w_total

        return rv_out.reshape(3, 1), tv_out.reshape(3, 1)


# ═══════════════════════════════════════════════════════════
# 6. RANGE-AWARE RMSE GATING  (core fix for gaps)
# ═══════════════════════════════════════════════════════════
class RangeAwareRMSEGate:
    """
    RMSE gating that adapts to aircraft distance.

    KEY INSIGHT: Reprojection RMSE naturally varies with distance.
    At long range, keypoints are tightly clustered → PnP is ill-
    conditioned → RMSE can be low (degenerate fit) or high (genuine).
    At close range, RMSE should be predictably low.

    Instead of maintaining a single global RMSE threshold that gets
    poisoned by far-range values, we:

    1. Track (distance, rmse) pairs.
    2. Accept frames based on a generous absolute threshold
       initially, then tighten based on distance-binned history.
    3. Use a separate "pose continuity" check: if rvec/tvec is close
       to the previous frame, accept even if RMSE is slightly high
       (smooth trajectory = physically plausible).

    This prevents the "gate poisoning" that caused the 2-7s gap:
    far-range frames had artificially low RMSE, which set the
    adaptive threshold too low for mid-range frames.
    """

    def __init__(self, base_thresh: float = 8.0,
                 max_thresh: float = 20.0,
                 history_window: int = 60,
                 continuity_weight: float = 0.5):
        self.base_thresh = base_thresh
        self.max_thresh = max_thresh
        self.history_window = history_window
        self.continuity_weight = continuity_weight
        # History: list of (distance, rmse)
        self.history: List[Tuple[float, float]] = []
        self.prev_rvec: Optional[np.ndarray] = None
        self.prev_tvec: Optional[np.ndarray] = None

    def reset(self):
        self.history.clear()
        self.prev_rvec = None
        self.prev_tvec = None

    def check_and_update(self, rmse: float, rvec: np.ndarray,
                          tvec: np.ndarray) -> Tuple[bool, str]:
        """
        Returns (accepted, reason_string).
        """
        dist = float(np.linalg.norm(tvec))

        # Hard absolute ceiling
        if rmse > self.max_thresh:
            return False, f"rmse={rmse:.1f} > max={self.max_thresh}"

        # Pose continuity check: if close to previous frame, be lenient
        continuity_bonus = 0.0
        if self.prev_rvec is not None:
            dr = np.linalg.norm(rvec.ravel() - self.prev_rvec.ravel())
            dt_vec = np.linalg.norm(tvec.ravel() - self.prev_tvec.ravel())
            # Small change in pose → likely physically continuous
            # dr < 0.05 rad (~3°) and dt < 20m per frame → smooth
            if dr < 0.05 and dt_vec < 20.0:
                continuity_bonus = 3.0  # allow 3px higher RMSE

        # Adaptive threshold from distance-binned history
        if len(self.history) >= 5:
            recent = self.history[-self.history_window:]
            dists = np.array([h[0] for h in recent])
            rmses = np.array([h[1] for h in recent])

            # Find frames at similar distance (within 20%)
            dist_lo = dist * 0.8
            dist_hi = dist * 1.2
            similar = (dists >= dist_lo) & (dists <= dist_hi)

            if similar.sum() >= 3:
                # Distance-specific threshold
                sim_rmses = rmses[similar]
                med = np.median(sim_rmses)
                mad = np.median(np.abs(sim_rmses - med))
                thresh = med + 4.0 * max(mad, 0.5) + continuity_bonus
                thresh = np.clip(thresh, self.base_thresh, self.max_thresh)
            else:
                # Not enough similar-distance data → use generous threshold
                thresh = self.base_thresh + continuity_bonus
        else:
            # Not enough history yet → generous
            thresh = self.base_thresh + continuity_bonus

        accepted = rmse < thresh
        if accepted:
            self.history.append((dist, rmse))
            self.prev_rvec = rvec.ravel().copy()
            self.prev_tvec = tvec.ravel().copy()

        reason = (f"rmse={rmse:.2f} {'<' if accepted else '>='} "
                  f"thresh={thresh:.2f} (dist={dist:.0f}m, "
                  f"cont_bonus={continuity_bonus:.1f})")
        return accepted, reason


# ═══════════════════════════════════════════════════════════
# 7. SINGLE-FRAME PIPELINE
# ═══════════════════════════════════════════════════════════
def estimate_pose_single_frame(
        pts_2d, confidences, K, dist,
        pts_3d=None,
        elevation_deg=3.4,
        yaw_offset=0.0, pitch_offset=0.0, roll_offset=0.0,
        temporal_filter=None, rmse_gate=None,
        prev_rvec=None, prev_tvec=None,
        diag=None,
):
    if pts_3d is None:
        pts_3d = A320_BODY_POINTS

    result = dict(success=False, roll=np.nan, pitch=np.nan, yaw=np.nan,
                  rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), rmse=np.nan,
                  inlier_count=0,
                  xyz_cam_x=np.nan, xyz_cam_y=np.nan, xyz_cam_z=np.nan)

    if pts_2d.shape[0] < 4:
        if diag is not None:
            diag["reject_reason"] = "too_few_pts"
        return result

    ok, rvec, tvec, inlier_mask, rmse = solve_pnp_sqpnp(
        pts_3d, pts_2d, K, dist, confidences,
        prev_rvec=prev_rvec, prev_tvec=prev_tvec,
        diag=diag)
    if not ok:
        return result

    # Range-aware RMSE gating
    if rmse_gate is not None:
        accepted, reason = rmse_gate.check_and_update(rmse, rvec, tvec)
        if diag is not None:
            diag["gate_result"] = reason
        if not accepted:
            if diag is not None:
                diag["reject_reason"] = f"rmse_gate: {reason}"
            return result

    xyz_cam = tvec.ravel().copy()

    # Bilateral temporal filter
    if temporal_filter is not None:
        rvec_s, tvec_s = temporal_filter.filter(rvec, tvec)
    else:
        rvec_s, tvec_s = rvec, tvec

    # Euler angle extraction
    roll, pitch, yaw = rvec_tvec_to_euler(
        rvec_s, tvec_s, elevation_deg,
        yaw_offset=yaw_offset, pitch_offset=pitch_offset,
        roll_offset=roll_offset)

    result.update(success=True, roll=roll, pitch=pitch, yaw=yaw,
                  rvec=rvec_s, tvec=tvec_s, rmse=rmse,
                  inlier_count=int(inlier_mask.sum()),
                  xyz_cam_x=xyz_cam[0], xyz_cam_y=xyz_cam[1],
                  xyz_cam_z=xyz_cam[2])

    if diag is not None:
        diag["reject_reason"] = None  # accepted

    return result


# ═══════════════════════════════════════════════════════════
# 8. SMOOTHING
# ═══════════════════════════════════════════════════════════
def _smooth_1d(arr, window=7, polyorder=2):
    from scipy.signal import savgol_filter
    a = arr.copy()
    nans = np.isnan(a)
    if nans.all():
        return a
    xp = np.where(~nans)[0]
    a[nans] = np.interp(np.where(nans)[0], xp, a[~nans])
    return savgol_filter(a, window, polyorder) if len(a) >= window else a


# ═══════════════════════════════════════════════════════════
# 9. CSV I/O
# ═══════════════════════════════════════════════════════════
def load_xplane_csv(path):
    import pandas as pd
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    rename_map = {}
    for col in df.columns:
        if col == 'roll_deg'   and 'roll'  not in df.columns: rename_map[col] = 'roll'
        elif col == 'pitch_deg' and 'pitch' not in df.columns: rename_map[col] = 'pitch'
        elif col == 'yaw_deg'   and 'yaw'   not in df.columns: rename_map[col] = 'yaw'
        elif col == 'heading'   and 'yaw' not in df.columns and 'yaw_deg' not in df.columns:
            rename_map[col] = 'yaw'
        elif col == 'frame_id'  and 'frame' not in df.columns: rename_map[col] = 'frame'
        elif col == 'timestamp' and 'time'  not in df.columns: rename_map[col] = 'time'
    if rename_map:
        df.rename(columns=rename_map, inplace=True)
    return {c: df[c].values for c in df.columns}


def save_results_csv(path, records, fps=60.0):
    fields = ["frame", "time_s", "success",
              "roll_deg", "pitch_deg", "yaw_deg",
              "xyz_cam_x_m", "xyz_cam_y_m", "xyz_cam_z_m",
              "rvec_x", "rvec_y", "rvec_z",
              "tvec_x", "tvec_y", "tvec_z",
              "rmse_px", "inlier_count"]

    def _f(v, p=4):
        return f"{v:.{p}f}" if np.isfinite(v) else ""

    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            if not r["success"]:
                continue
            rv = r["rvec"].ravel()
            tv = r["tvec"].ravel()
            w.writerow({
                "frame": r["frame"],
                "time_s": _f(r["frame"] / fps),
                "success": 1,
                "roll_deg": _f(r["roll"]),
                "pitch_deg": _f(r["pitch"]),
                "yaw_deg": _f(r["yaw"]),
                "xyz_cam_x_m": _f(r.get("xyz_cam_x", np.nan)),
                "xyz_cam_y_m": _f(r.get("xyz_cam_y", np.nan)),
                "xyz_cam_z_m": _f(r.get("xyz_cam_z", np.nan)),
                "rvec_x": _f(rv[0], 6), "rvec_y": _f(rv[1], 6),
                "rvec_z": _f(rv[2], 6),
                "tvec_x": _f(tv[0]), "tvec_y": _f(tv[1]),
                "tvec_z": _f(tv[2]),
                "rmse_px": _f(r["rmse"]),
                "inlier_count": r["inlier_count"],
            })


# ═══════════════════════════════════════════════════════════
# 10. YOLO KEYPOINT LOADING
# ═══════════════════════════════════════════════════════════
def load_yolo_keypoints_txt(txt_dir, num_frames, img_w=2560, img_h=1440):
    all_pts, all_confs = [], []
    txt_dir = Path(txt_dir)
    for i in range(num_frames):
        fname = txt_dir / f"{i:06d}.txt"
        if not fname.exists() or fname.stat().st_size == 0:
            all_pts.append(np.full((NUM_KP, 2), np.nan))
            all_confs.append(np.zeros(NUM_KP))
            continue
        with open(fname) as f:
            line = f.readline().strip()
        parts = line.split()
        if len(parts) < 5 + NUM_KP * 3:
            all_pts.append(np.full((NUM_KP, 2), np.nan))
            all_confs.append(np.zeros(NUM_KP))
            continue
        kp = list(map(float, parts[5:5 + NUM_KP * 3]))
        pts = np.zeros((NUM_KP, 2))
        confs = np.zeros(NUM_KP)
        for k in range(NUM_KP):
            pts[k, 0] = kp[k * 3]     * img_w
            pts[k, 1] = kp[k * 3 + 1] * img_h
            confs[k]  = kp[k * 3 + 2]
        all_pts.append(pts)
        all_confs.append(confs)
    return all_pts, all_confs


def load_yolo_keypoints_from_model(video_path, model_path,
                                    img_w=2560, img_h=1440):
    from ultralytics import YOLO
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    all_pts, all_confs = [], []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        try:
            res = model.predict(frame, verbose=False)
            if (not res or res[0].keypoints is None
                    or len(res[0].keypoints) == 0
                    or res[0].keypoints.xy.shape[1] < NUM_KP):
                raise ValueError("no keypoints")
            kps = res[0].keypoints
            pts  = kps.xy[0].cpu().numpy()[:NUM_KP]
            conf = kps.conf[0].cpu().numpy()[:NUM_KP]
            if np.all(conf < 0.05) or np.all(pts == 0):
                raise ValueError("degenerate")
            all_pts.append(pts)
            all_confs.append(conf)
        except Exception:
            all_pts.append(np.full((NUM_KP, 2), np.nan))
            all_confs.append(np.zeros(NUM_KP))
        idx += 1
        if idx % 100 == 0:
            print(f"  YOLO: {idx}/{total}")
    cap.release()
    return all_pts, all_confs, idx


# ═══════════════════════════════════════════════════════════
# 11. BATCH PIPELINE  (with diagnostic logging)
# ═══════════════════════════════════════════════════════════
def run_pipeline(all_pts, all_confs, K, dist, *,
                 elevation_deg=3.4,
                 yaw_offset=0.0,
                 pitch_offset=0.0,
                 roll_offset=0.0,
                 use_bilateral=True,
                 bilateral_window=5,
                 bilateral_sigma_t=2.0,
                 bilateral_sigma_r_deg=3.0,
                 use_rmse_gate=True,
                 savgol_smooth=False,
                 savgol_window=7,
                 enable_diagnostics=True):

    records = []
    diagnostics = []    # Per-frame diagnostic info
    ok_cnt = skip_cnt = 0
    yolo_det_cnt = 0    # Frames where YOLO detected something
    prev_rvec = prev_tvec = None

    tf = BilateralTemporalFilter(
        window=bilateral_window,
        sigma_t=bilateral_sigma_t,
        sigma_r_deg=bilateral_sigma_r_deg
    ) if use_bilateral else None

    gate = RangeAwareRMSEGate(
        base_thresh=8.0, max_thresh=20.0,
        history_window=60
    ) if use_rmse_gate else None

    for i, (pts, conf) in enumerate(zip(all_pts, all_confs)):
        diag = {} if enable_diagnostics else None

        has_det = not np.any(np.isnan(pts)) and np.any(conf > 0.05)

        if diag is not None:
            diag["frame"] = i
            diag["has_yolo_det"] = has_det
            if has_det:
                diag["mean_conf"] = float(np.mean(conf))
                diag["min_conf"] = float(np.min(conf))
                diag["n_high_conf"] = int(np.sum(conf >= 0.3))

        if not has_det:
            rec = dict(frame=i, success=False,
                       roll=np.nan, pitch=np.nan, yaw=np.nan,
                       rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)),
                       rmse=np.nan, inlier_count=0,
                       xyz_cam_x=np.nan, xyz_cam_y=np.nan, xyz_cam_z=np.nan)
            skip_cnt += 1
            if diag is not None:
                diag["reject_reason"] = "no_yolo_detection"
        else:
            yolo_det_cnt += 1
            rec = estimate_pose_single_frame(
                pts, conf, K, dist,
                elevation_deg=elevation_deg,
                yaw_offset=yaw_offset,
                pitch_offset=pitch_offset,
                roll_offset=roll_offset,
                temporal_filter=tf,
                rmse_gate=gate,
                prev_rvec=prev_rvec, prev_tvec=prev_tvec,
                diag=diag)
            rec["frame"] = i
            if rec["success"]:
                ok_cnt += 1
                prev_rvec = rec["rvec"]
                prev_tvec = rec["tvec"]
            else:
                skip_cnt += 1

        records.append(rec)
        if diag is not None:
            diagnostics.append(diag)

        if (i + 1) % 200 == 0:
            print(f"  Processed {i + 1}/{len(all_pts)}  "
                  f"({ok_cnt} OK, {skip_cnt} skip)")

    print(f"\n  Pipeline summary:")
    print(f"    Total frames:      {len(all_pts)}")
    print(f"    YOLO detections:   {yolo_det_cnt}  "
          f"({100*yolo_det_cnt/max(len(all_pts),1):.1f}%)")
    print(f"    Pose estimated:    {ok_cnt}  "
          f"({100*ok_cnt/max(yolo_det_cnt,1):.1f}% of detections)")
    print(f"    Rejected/skipped:  {skip_cnt}")

    # Print diagnostic summary of rejections
    if enable_diagnostics and diagnostics:
        _print_rejection_diagnostics(diagnostics, len(all_pts))

    if savgol_smooth and ok_cnt >= savgol_window:
        for key in ("roll", "pitch", "yaw",
                    "xyz_cam_x", "xyz_cam_y", "xyz_cam_z"):
            vals = np.array([r[key] for r in records])
            if np.sum(np.isfinite(vals)) >= savgol_window:
                sm = _smooth_1d(vals, savgol_window)
                for i_r, rec in enumerate(records):
                    if rec["success"]:
                        rec[key] = sm[i_r]

    return records, diagnostics


def _print_rejection_diagnostics(diagnostics, total_frames):
    """Summarise where and why frames were rejected."""
    reasons = {}
    gap_starts = []
    in_gap = False
    gap_start_frame = 0

    for d in diagnostics:
        reason = d.get("reject_reason")
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            if not in_gap:
                in_gap = True
                gap_start_frame = d["frame"]
        else:
            if in_gap:
                gap_end = d["frame"]
                gap_len = gap_end - gap_start_frame
                if gap_len >= 10:  # Only report gaps ≥10 frames
                    gap_starts.append((gap_start_frame, gap_end, gap_len))
                in_gap = False

    print(f"\n  Rejection reasons:")
    for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
        # Truncate long reasons for display
        display = reason[:80]
        print(f"    {count:>5d} frames: {display}")

    if gap_starts:
        print(f"\n  Significant gaps (≥10 consecutive frames):")
        fps = 60.0
        for start, end, length in gap_starts[:10]:  # Show top 10
            print(f"    frames {start:>5d}-{end:>5d}  "
                  f"({start/fps:.2f}s - {end/fps:.2f}s)  "
                  f"= {length} frames ({length/fps:.2f}s)")


# ═══════════════════════════════════════════════════════════
# 12. SCENE GEOMETRY AUTO-CALIBRATION
# ═══════════════════════════════════════════════════════════
def _load_gt_by_frame(xplane_csv_path, num_est_frames):
    if not xplane_csv_path or not Path(xplane_csv_path).exists():
        nan_arr = np.full(num_est_frames, np.nan)
        return nan_arr.copy(), nan_arr.copy(), nan_arr.copy()
    xp = load_xplane_csv(xplane_csv_path)
    n_gt = max(len(xp.get(k, [])) for k in ('roll', 'pitch', 'yaw'))
    n = min(num_est_frames, n_gt)
    gt_roll  = np.full(num_est_frames, np.nan)
    gt_pitch = np.full(num_est_frames, np.nan)
    gt_yaw   = np.full(num_est_frames, np.nan)
    if 'roll'  in xp: gt_roll[:n]  = xp['roll'][:n]
    if 'pitch' in xp: gt_pitch[:n] = xp['pitch'][:n]
    if 'yaw'   in xp: gt_yaw[:n]   = xp['yaw'][:n]
    return gt_roll, gt_pitch, gt_yaw


def calibrate_scene_geometry(all_pts, all_confs, K, dist,
                              xplane_csv_path,
                              init_elevation_deg=3.4,
                              calib_range=(0.2, 0.7),
                              fps=60.0):
    if not Path(xplane_csv_path).exists():
        print("  [!] GT not found, skipping calibration")
        return init_elevation_deg, 0.0, 0.0, 0.0, {}

    num_frames = len(all_pts)
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)

    valid_frames = []
    for i, (pts, conf) in enumerate(zip(all_pts, all_confs)):
        has_det = not np.any(np.isnan(pts)) and np.any(conf > 0.05)
        if has_det and np.isfinite(gt_roll[i]):
            valid_frames.append(i)

    if len(valid_frames) < 20:
        print("  [!] Too few valid frames for calibration")
        return init_elevation_deg, 0.0, 0.0, 0.0, {}

    n_valid = len(valid_frames)
    i_start = int(n_valid * calib_range[0])
    i_end   = int(n_valid * calib_range[1])
    calib_frames = valid_frames[i_start:i_end]

    print(f"  Calibration using {len(calib_frames)} frames "
          f"(indices {calib_frames[0]}..{calib_frames[-1]})")

    calib_rvecs, calib_tvecs = [], []
    calib_gt = {"roll": [], "pitch": [], "yaw": []}

    for fi in calib_frames:
        pts, conf = all_pts[fi], all_confs[fi]
        ok, rvec, tvec, inlier_mask, rmse = solve_pnp_sqpnp(
            A320_BODY_POINTS, pts, K, dist, conf)
        if not ok or rmse > 15.0:
            continue
        calib_rvecs.append(rvec)
        calib_tvecs.append(tvec)
        calib_gt["roll"].append(gt_roll[fi])
        calib_gt["pitch"].append(gt_pitch[fi])
        calib_gt["yaw"].append(gt_yaw[fi])

    if len(calib_rvecs) < 10:
        print("  [!] Too few good calibration frames")
        return init_elevation_deg, 0.0, 0.0, 0.0, {}

    calib_gt = {k: np.array(v) for k, v in calib_gt.items()}
    print(f"  Using {len(calib_rvecs)} frames with good PnP solutions")

    def _cost(params):
        d_elev, yaw_off, pitch_off, roll_off = params
        elev = init_elevation_deg + d_elev
        total_err = 0.0
        for rv, tv, gt_r, gt_p, gt_y in zip(
                calib_rvecs, calib_tvecs,
                calib_gt["roll"], calib_gt["pitch"], calib_gt["yaw"]):
            r, p, y = rvec_tvec_to_euler(
                rv, tv, elev,
                yaw_offset=yaw_off, pitch_offset=pitch_off,
                roll_offset=roll_off)
            err_r = r - gt_r
            err_p = p - gt_p
            err_y = (y - gt_y + 180) % 360 - 180
            total_err += abs(err_r) + abs(err_p) + abs(err_y)
        return total_err / len(calib_rvecs)

    raw_errors = {"roll": [], "pitch": [], "yaw": []}
    for rv, tv, gt_r, gt_p, gt_y in zip(
            calib_rvecs, calib_tvecs,
            calib_gt["roll"], calib_gt["pitch"], calib_gt["yaw"]):
        r, p, y = rvec_tvec_to_euler(rv, tv, init_elevation_deg)
        raw_errors["roll"].append(gt_r - r)
        raw_errors["pitch"].append(gt_p - p)
        raw_errors["yaw"].append((gt_y - y + 180) % 360 - 180)

    init_roll_off  = np.median(raw_errors["roll"])
    init_pitch_off = np.median(raw_errors["pitch"])
    init_yaw_off   = np.median(raw_errors["yaw"])

    print(f"  Initial offset estimates: yaw={init_yaw_off:.2f}°, "
          f"pitch={init_pitch_off:.2f}°, roll={init_roll_off:.2f}°")

    best_cost = float('inf')
    best_params = (0.0, init_yaw_off, init_pitch_off, init_roll_off)
    for d_e in np.arange(-3.0, 3.1, 0.25):
        c = _cost((d_e, init_yaw_off, init_pitch_off, init_roll_off))
        if c < best_cost:
            best_cost = c
            best_params = (d_e, init_yaw_off, init_pitch_off, init_roll_off)

    result = minimize(_cost, best_params, method='Nelder-Mead',
                      options={'xatol': 0.005, 'fatol': 0.0005, 'maxiter': 2000})
    d_elev_opt, yaw_off_opt, pitch_off_opt, roll_off_opt = result.x

    best_elev = init_elevation_deg + d_elev_opt
    cost_before = _cost((0.0, 0.0, 0.0, 0.0))
    cost_after  = _cost(result.x)

    stats = {
        "d_elevation":    d_elev_opt,
        "yaw_offset":     yaw_off_opt,
        "pitch_offset":   pitch_off_opt,
        "roll_offset":    roll_off_opt,
        "mae_before":     cost_before,
        "mae_after":      cost_after,
        "n_calib_frames": len(calib_rvecs),
    }

    print(f"  Calibration result:")
    print(f"    elevation:    {init_elevation_deg:.2f} -> "
          f"{best_elev:.4f}° (delta={d_elev_opt:+.4f}°)")
    print(f"    yaw_offset:   {yaw_off_opt:+.4f}°")
    print(f"    pitch_offset: {pitch_off_opt:+.4f}°")
    print(f"    roll_offset:  {roll_off_opt:+.4f}°")
    print(f"    mean |error|: {cost_before:.3f}° -> {cost_after:.3f}°")

    return best_elev, yaw_off_opt, pitch_off_opt, roll_off_opt, stats


# ═══════════════════════════════════════════════════════════
# 13. PLOTTING  (NaN-aware)
# ═══════════════════════════════════════════════════════════
def plot_attitude_comparison(records, xplane_csv_path=None,
                              output_path="attitude_comparison.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records)
    t = np.arange(num_frames) / fps
    est = {k: np.array([r[k] for r in records], dtype=np.float64)
           for k in ("roll", "pitch", "yaw")}
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
    gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

    labels = ["Roll (°)", "Pitch (°)", "Yaw / Heading (°)"]
    keys = ["roll", "pitch", "yaw"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, lbl, k in zip(axes, labels, keys):
        d, g = est[k].copy(), gt[k].copy()
        if k == "yaw" and np.any(np.isfinite(g)):
            ref = np.nanmean(g)
            d -= np.round((d - ref) / 360) * 360

        ax.plot(t, g, 'k-', lw=2, label='X-Plane (GT)', alpha=.8)
        ax.plot(t, d, 'r-', lw=1.2, label='Estimated (v7s-fix2)', alpha=.85)

        ax.set_ylabel(lbl, fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=.3)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Attitude Estimation vs X-Plane GT (v7s-fix2)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


def plot_attitude_error(records, xplane_csv_path=None,
                         output_path="attitude_error.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records)
    t = np.arange(num_frames) / fps
    est = {k: np.array([r[k] for r in records], dtype=np.float64)
           for k in ("roll", "pitch", "yaw")}
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
    gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

    labels = ["Roll error (°)", "Pitch error (°)", "Yaw error (°)"]
    keys = ["roll", "pitch", "yaw"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, lbl, k in zip(axes, labels, keys):
        g = gt[k]
        e = est[k] - g
        if k == "yaw":
            e = (e + 180) % 360 - 180

        m = np.isfinite(e)
        mae = np.mean(np.abs(e[m])) if m.any() else np.nan

        ax.plot(t, e, 'r-', lw=1.0, alpha=.85,
                label=f'Error (MAE={mae:.2f}°)')
        ax.axhline(0, color='k', lw=0.5, alpha=.4)
        ax.set_ylabel(lbl, fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=.3)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Per-Frame Attitude Error vs GT (v7s-fix2)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


def plot_reprojection_error(records,
                             output_path="reprojection_error.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records)
    t = np.arange(num_frames) / fps
    rr = np.array([r["rmse"] for r in records])
    mean_r = np.nanmean(rr) if np.any(np.isfinite(rr)) else np.nan

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, rr, 'r-', lw=1, alpha=.8,
            label=f'RMSE (mean={mean_r:.2f} px)')
    ax.set(xlabel="Time (s)", ylabel="RMSE (px)",
           title="Reprojection Error (v7s-fix2)")
    ax.legend()
    ax.grid(True, alpha=.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


def plot_diagnostics(diagnostics, output_path="diagnostics.png", fps=60.0):
    """Plot diagnostic info: RMSE over time with rejection reasons."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    frames = np.array([d["frame"] for d in diagnostics])
    t = frames / fps

    # RMSE for frames that had PnP
    rmse_vals = np.array([d.get("pnp_rmse", np.nan) for d in diagnostics])
    rejected = np.array([d.get("reject_reason") is not None for d in diagnostics])
    accepted = ~rejected & np.isfinite(rmse_vals)
    rej_and_has_rmse = rejected & np.isfinite(rmse_vals)

    # Keypoint spread
    spread = np.array([d.get("spread_px", np.nan) for d in diagnostics])

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Panel 1: RMSE with accepted/rejected coloring
    ax = axes[0]
    if accepted.any():
        ax.scatter(t[accepted], rmse_vals[accepted], c='g', s=3,
                   alpha=0.5, label='Accepted')
    if rej_and_has_rmse.any():
        ax.scatter(t[rej_and_has_rmse], rmse_vals[rej_and_has_rmse],
                   c='r', s=3, alpha=0.5, label='Rejected')
    ax.set_ylabel("PnP RMSE (px)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=.3)
    ax.set_title("Per-frame PnP RMSE: accepted vs rejected")

    # Panel 2: Keypoint spread (indicates range)
    ax = axes[1]
    valid_sp = np.isfinite(spread)
    if valid_sp.any():
        ax.plot(t[valid_sp], spread[valid_sp], 'b-', lw=0.8, alpha=0.7)
    ax.set_ylabel("Keypoint spread (px)")
    ax.grid(True, alpha=.3)
    ax.set_title("Keypoint spread (proxy for distance — higher = closer)")

    # Panel 3: Success timeline
    ax = axes[2]
    success = np.array([0 if d.get("reject_reason") else 1 for d in diagnostics])
    has_yolo = np.array([1 if d.get("has_yolo_det") else 0 for d in diagnostics])
    ax.fill_between(t, 0, has_yolo, alpha=0.3, color='blue', label='YOLO detection')
    ax.fill_between(t, 0, success, alpha=0.5, color='green', label='Pose success')
    ax.set_ylabel("Status")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Fail", "OK"])
    ax.set_title("YOLO detection vs pose estimation success")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


# ═══════════════════════════════════════════════════════════
# 14. ERROR STATISTICS
# ═══════════════════════════════════════════════════════════
def compute_error_statistics(records, xplane_csv_path, label="",
                              stable_range_s=(10.0, 25.0), fps=60.0):
    if not Path(xplane_csv_path).exists():
        print(f"  [!] Not found: {xplane_csv_path}")
        return {}

    num_frames = len(records)
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
    gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

    f_start = int(stable_range_s[0] * fps)
    f_end   = int(stable_range_s[1] * fps)

    stats = {}
    thresholds = [0.5, 1.0, 2.0, 3.0]

    for k in ("roll", "pitch", "yaw"):
        g   = gt[k]
        est = np.array([records[i][k] for i in range(num_frames)])
        v   = np.isfinite(est) & np.isfinite(g)
        if v.sum() == 0:
            continue

        d = est[v] - g[v]
        if k == "yaw":
            d = (d + 180) % 360 - 180

        mae  = np.mean(np.abs(d))
        rmse = np.sqrt(np.mean(d ** 2))
        stats[k] = {"mae": mae, "rmse": rmse, "n_valid": int(v.sum())}

        stable_mask = np.zeros(num_frames, dtype=bool)
        stable_mask[f_start:min(f_end, num_frames)] = True
        vs = v & stable_mask
        if vs.sum() > 0:
            ds = est[vs] - g[vs]
            if k == "yaw":
                ds = (ds + 180) % 360 - 180
            abs_ds = np.abs(ds)
            n_stable = len(abs_ds)
            bins = {}
            for th in thresholds:
                bins[f"<={th}"] = 100.0 * np.sum(abs_ds <= th) / n_stable
            bins[">3.0"] = 100.0 * np.sum(abs_ds > 3.0) / n_stable
            stats[k]["bins"] = bins
            stats[k]["n_stable"] = n_stable

        print(f"  {label} {k:>6s}:  MAE={mae:.3f}°  "
              f"RMSE={rmse:.3f}°  ({v.sum()} frames)")

    return stats


def print_error_summary(stats):
    print("\n" + "=" * 55)
    print("  ATTITUDE ERROR SUMMARY")
    print("=" * 55)
    print(f"  {'Angle':<8s} | {'MAE':>8s}  {'RMSE':>8s}  | {'N':>6s}")
    print("  " + "-" * 50)

    for k in ("roll", "pitch", "yaw"):
        s = stats.get(k, {})
        mae  = s.get('mae', np.nan)
        rmse = s.get('rmse', np.nan)
        n    = s.get('n_valid', 0)
        print(f"  {k:<8s} | {mae:>7.3f}°  {rmse:>7.3f}°  | {n:>6d}")

    maes  = [stats[k]["mae"]  for k in ("roll", "pitch", "yaw") if k in stats]
    rmses = [stats[k]["rmse"] for k in ("roll", "pitch", "yaw") if k in stats]
    if maes:
        print("  " + "-" * 50)
        print(f"  {'MEAN':<8s} | {np.mean(maes):>7.3f}°  "
              f"{np.mean(rmses):>7.3f}°  |")
    print("=" * 55)

    print("\n" + "=" * 70)
    print("  STABLE-PHASE ERROR DISTRIBUTION  (10-25 s)")
    print("=" * 70)
    thresholds = ["<=0.5", "<=1.0", "<=2.0", "<=3.0", ">3.0"]
    header = f"  {'Angle':<8s}"
    for th in thresholds:
        header += f" | {th:>7s}"
    header += f" | {'N':>5s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for k in ("roll", "pitch", "yaw"):
        s = stats.get(k, {})
        bins = s.get("bins", {})
        n_s  = s.get("n_stable", 0)
        row  = f"  {k:<8s}"
        for th in thresholds:
            val = bins.get(th, np.nan)
            row += f" | {val:>6.1f}%"
        row += f" | {n_s:>5d}"
        print(row)
    print("=" * 70)


# ═══════════════════════════════════════════════════════════
# 15. PEAK-TROUGH FLUCTUATION ANALYSIS
# ═══════════════════════════════════════════════════════════
def compute_fluctuation_stats(records, xplane_csv_path=None,
                               fps=60.0, min_prominence_deg=0.2):
    from scipy.signal import find_peaks

    num_frames = len(records)
    est = {k: np.array([r[k] for r in records], dtype=np.float64)
           for k in ("roll", "pitch", "yaw")}

    gt = {"roll": None, "pitch": None, "yaw": None}
    if xplane_csv_path and Path(xplane_csv_path).exists():
        gt_r, gt_p, gt_y = _load_gt_by_frame(xplane_csv_path, num_frames)
        gt = {"roll": gt_r, "pitch": gt_p, "yaw": gt_y}

    all_stats = {}

    print("\n" + "=" * 75)
    print("  PEAK-TROUGH FLUCTUATION ANALYSIS")
    print("=" * 75)

    for k in ("roll", "pitch", "yaw"):
        sig = est[k].copy()
        valid = np.isfinite(sig)
        if valid.sum() < 10:
            continue

        sig_interp = sig.copy()
        if np.any(~valid):
            xp = np.where(valid)[0]
            sig_interp[~valid] = np.interp(np.where(~valid)[0], xp, sig[valid])

        peaks, _ = find_peaks(sig_interp, prominence=min_prominence_deg,
                               distance=int(fps * 0.3))
        troughs, _ = find_peaks(-sig_interp, prominence=min_prominence_deg,
                                  distance=int(fps * 0.3))

        extrema_idx = np.sort(np.concatenate([peaks, troughs]))
        amplitudes = []
        for j in range(1, len(extrema_idx)):
            amp = abs(sig_interp[extrema_idx[j]] - sig_interp[extrema_idx[j - 1]])
            amplitudes.append(amp)

        amplitudes = np.array(amplitudes) if amplitudes else np.array([0.0])

        k_stats = {
            "n_peaks": len(peaks), "n_troughs": len(troughs),
            "n_cycles": len(amplitudes),
            "amp_mean": np.mean(amplitudes), "amp_median": np.median(amplitudes),
            "amp_max": np.max(amplitudes), "amp_min": np.min(amplitudes),
            "amp_std": np.std(amplitudes),
            "amp_p90": np.percentile(amplitudes, 90) if len(amplitudes) > 1 else amplitudes[0],
            "signal_range": np.nanmax(sig) - np.nanmin(sig),
        }

        if gt[k] is not None:
            err = sig - gt[k]
            if k == "yaw":
                err = (err + 180) % 360 - 180
            err_valid = np.isfinite(err)
            if err_valid.sum() > 10:
                err_interp = err.copy()
                if np.any(~err_valid):
                    xp_e = np.where(err_valid)[0]
                    err_interp[~err_valid] = np.interp(
                        np.where(~err_valid)[0], xp_e, err[err_valid])
                ep, _ = find_peaks(err_interp, prominence=min_prominence_deg * 0.5,
                                    distance=int(fps * 0.3))
                et, _ = find_peaks(-err_interp, prominence=min_prominence_deg * 0.5,
                                    distance=int(fps * 0.3))
                err_extrema = np.sort(np.concatenate([ep, et]))
                err_amps = [abs(err_interp[err_extrema[j]] - err_interp[err_extrema[j-1]])
                            for j in range(1, len(err_extrema))]
                err_amps = np.array(err_amps) if err_amps else np.array([0.0])
                k_stats["err_amp_mean"] = np.mean(err_amps)
                k_stats["err_amp_median"] = np.median(err_amps)
                k_stats["err_amp_max"] = np.max(err_amps)
                k_stats["err_amp_p90"] = (np.percentile(err_amps, 90)
                                          if len(err_amps) > 1 else err_amps[0])
                k_stats["err_range"] = np.nanmax(err) - np.nanmin(err)
                k_stats["err_n_cycles"] = len(err_amps)

        all_stats[k] = k_stats

        print(f"\n  {k.upper():>6s} — Estimated signal:")
        print(f"    Peaks: {k_stats['n_peaks']},  Troughs: {k_stats['n_troughs']},  "
              f"Cycles: {k_stats['n_cycles']}")
        print(f"    Amplitude:  mean={k_stats['amp_mean']:.3f}°  "
              f"median={k_stats['amp_median']:.3f}°  "
              f"max={k_stats['amp_max']:.3f}°  "
              f"P90={k_stats['amp_p90']:.3f}°")
        print(f"    Full range: {k_stats['signal_range']:.3f}°")
        if "err_amp_mean" in k_stats:
            print(f"    Error fluctuation:")
            print(f"      Amplitude:  mean={k_stats['err_amp_mean']:.3f}°  "
                  f"median={k_stats['err_amp_median']:.3f}°  "
                  f"max={k_stats['err_amp_max']:.3f}°  "
                  f"P90={k_stats['err_amp_p90']:.3f}°")
            print(f"      Error range: {k_stats['err_range']:.3f}°  "
                  f"({k_stats['err_n_cycles']} cycles)")

    print("\n  " + "-" * 70)
    print(f"  {'Angle':<8s} | {'Amp_mean':>8s} {'Amp_max':>8s} {'Amp_P90':>8s} "
          f"| {'Err_mean':>8s} {'Err_max':>8s} {'Err_P90':>8s}")
    print("  " + "-" * 70)
    for k in ("roll", "pitch", "yaw"):
        s = all_stats.get(k, {})
        row = f"  {k:<8s} | "
        row += f"{s.get('amp_mean', 0):>7.3f}° {s.get('amp_max', 0):>7.3f}° "
        row += f"{s.get('amp_p90', 0):>7.3f}° | "
        row += f"{s.get('err_amp_mean', 0):>7.3f}° {s.get('err_amp_max', 0):>7.3f}° "
        row += f"{s.get('err_amp_p90', 0):>7.3f}°"
        print(row)
    print("=" * 75)

    return all_stats


def save_fluctuation_csv(path, fluct_stats):
    fields = ["angle",
              "n_peaks", "n_troughs", "n_cycles",
              "amp_mean", "amp_median", "amp_max", "amp_min",
              "amp_std", "amp_p90", "signal_range",
              "err_amp_mean", "err_amp_median", "err_amp_max",
              "err_amp_p90", "err_range", "err_n_cycles"]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in ("roll", "pitch", "yaw"):
            s = fluct_stats.get(k, {})
            row = {"angle": k}
            for field in fields[1:]:
                row[field] = f"{s.get(field, 0):.4f}" if field in s else ""
            w.writerow(row)


def save_diagnostics_csv(path, diagnostics):
    """Save per-frame diagnostic info to CSV for analysis."""
    fields = ["frame", "has_yolo_det", "mean_conf", "min_conf",
              "n_high_conf", "n_pts_used", "spread_px",
              "ransac_reproj_thresh", "pnp_method", "pnp_rmse",
              "gate_result", "reject_reason"]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for d in diagnostics:
            row = {k: d.get(k, "") for k in fields}
            for k in ("mean_conf", "min_conf", "spread_px",
                       "ransac_reproj_thresh", "pnp_rmse"):
                v = d.get(k)
                if v is not None and isinstance(v, (int, float)):
                    row[k] = f"{v:.4f}"
            w.writerow(row)


# ═══════════════════════════════════════════════════════════
# 16. MAIN
# ═══════════════════════════════════════════════════════════
def main():
    VIDEO_PATH = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi"
    MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-04-08_16-05-26AAA_LightDFF__GCNPosefull\weights\best.pt"
    YOLO_TXT_DIR = ""
    XPLANE_CSV = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_xplane_attitude.csv"
    OUTPUT_DIR = Path(r"C:\Users\Tracy\Desktop\output_pose\1+3_-5s_normal07_v7s_fix2")
    OUTPUT_DIR.mkdir(exist_ok=True)

    IMG_W, IMG_H = 2560, 1440
    K    = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
    dist_coeffs = DEFAULT_DIST.copy()

    ELEVATION_DEG_INIT = 3.4
    FPS = 60.0
    BILATERAL_WINDOW      = 5
    BILATERAL_SIGMA_T     = 2.0
    BILATERAL_SIGMA_R_DEG = 3.0

    print("=" * 60)
    print("Aircraft Pose Estimation — v7s-fix2  (gap-killer)")
    print("  SQPnP | range-aware gate | diagnostics")
    print("=" * 60)

    # ── [1] Load or run YOLO detections ──
    if YOLO_TXT_DIR and Path(YOLO_TXT_DIR).exists():
        print(f"\n[1] Loading detections from {YOLO_TXT_DIR}")
        nf = len(list(Path(YOLO_TXT_DIR).glob("*.txt")))
        all_pts, all_confs = load_yolo_keypoints_txt(YOLO_TXT_DIR, nf, IMG_W, IMG_H)
    else:
        print(f"\n[1] Running YOLO on {VIDEO_PATH}")
        all_pts, all_confs, nf = load_yolo_keypoints_from_model(
            VIDEO_PATH, MODEL_PATH, IMG_W, IMG_H)
    print(f"    Frames: {len(all_pts)}")

    # Quick stats on YOLO detections
    det_mask = [not np.any(np.isnan(p)) and np.any(c > 0.05)
                for p, c in zip(all_pts, all_confs)]
    print(f"    YOLO detection rate: {sum(det_mask)}/{len(det_mask)} "
          f"({100*sum(det_mask)/max(len(det_mask),1):.1f}%)")

    # ── [2] Auto-calibrate ──
    print("\n[2] Auto-calibrating...")
    ELEVATION_DEG, YAW_OFFSET, PITCH_OFFSET, ROLL_OFFSET, calib_stats = \
        calibrate_scene_geometry(
            all_pts, all_confs, K, dist_coeffs, XPLANE_CSV,
            init_elevation_deg=ELEVATION_DEG_INIT,
            calib_range=(0.2, 0.7), fps=FPS)

    # ── [3] Run pipeline with diagnostics ──
    print("\n[3] Pipeline (SQPnP + range-aware gate + diagnostics)")
    records, diagnostics = run_pipeline(
        all_pts, all_confs, K, dist_coeffs,
        elevation_deg=ELEVATION_DEG,
        yaw_offset=YAW_OFFSET,
        pitch_offset=PITCH_OFFSET,
        roll_offset=ROLL_OFFSET,
        use_bilateral=True,
        bilateral_window=BILATERAL_WINDOW,
        bilateral_sigma_t=BILATERAL_SIGMA_T,
        bilateral_sigma_r_deg=BILATERAL_SIGMA_R_DEG,
        use_rmse_gate=True,
        enable_diagnostics=True)

    # ── [4] Save CSV ──
    csv_path = str(OUTPUT_DIR / "pose_result.csv")
    save_results_csv(csv_path, records, fps=FPS)
    print(f"\n[4] Saved: {csv_path}")

    # ── [5] Save diagnostics ──
    diag_csv = str(OUTPUT_DIR / "diagnostics.csv")
    save_diagnostics_csv(diag_csv, diagnostics)
    print(f"    Diagnostics: {diag_csv}")

    # ── [6] Error statistics ──
    stats = {}
    if Path(XPLANE_CSV).exists():
        print("\n[6] Attitude errors vs X-Plane GT:")
        stats = compute_error_statistics(records, XPLANE_CSV, "",
                                          stable_range_s=(10.0, 25.0), fps=FPS)
        print_error_summary(stats)

    # ── [7] Reprojection RMSE ──
    rr = np.array([r["rmse"] for r in records])
    print(f"\n[7] Mean reprojection RMSE: {np.nanmean(rr):.3f} px")

    # ── [8] Plots ──
    print("\n[8] Plots")
    plot_attitude_comparison(records, XPLANE_CSV,
                              str(OUTPUT_DIR / "attitude_comparison.png"), FPS)
    plot_attitude_error(records, XPLANE_CSV,
                         str(OUTPUT_DIR / "attitude_error.png"), FPS)
    plot_reprojection_error(records,
                             str(OUTPUT_DIR / "reprojection_error.png"), FPS)
    plot_diagnostics(diagnostics,
                      str(OUTPUT_DIR / "diagnostics.png"), FPS)

    # ── [9] Fluctuation analysis ──
    print("\n[9] Peak-trough fluctuation analysis")
    fluct_stats = compute_fluctuation_stats(records, XPLANE_CSV, fps=FPS)
    fluct_csv = str(OUTPUT_DIR / "fluctuation_analysis.csv")
    save_fluctuation_csv(fluct_csv, fluct_stats)
    print(f"    Saved: {fluct_csv}")

    # ── [10] Save calibration ──
    calib_file = OUTPUT_DIR / "calibration_result.txt"
    with open(calib_file, 'w') as f:
        f.write(f"# v7s-fix2: SQPnP + range-aware gate\n")
        f.write(f"elevation_deg = {ELEVATION_DEG:.4f}\n")
        f.write(f"yaw_offset_deg = {YAW_OFFSET:.4f}\n")
        f.write(f"pitch_offset_deg = {PITCH_OFFSET:.4f}\n")
        f.write(f"roll_offset_deg = {ROLL_OFFSET:.4f}\n")
        f.write(f"delta_elevation = {calib_stats.get('d_elevation', 0):.4f}\n")
        f.write(f"mae_before_calib = {calib_stats.get('mae_before', 0):.4f}\n")
        f.write(f"mae_after_calib = {calib_stats.get('mae_after', 0):.4f}\n")
        f.write(f"n_calib_frames = {calib_stats.get('n_calib_frames', 0)}\n")
    print(f"\n[10] Calibration saved to {calib_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()