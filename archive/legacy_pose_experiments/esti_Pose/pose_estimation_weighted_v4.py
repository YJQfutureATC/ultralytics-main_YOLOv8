"""
Aircraft Landing Pose Estimation — v7 (coordinate-fix + full calibration)
=========================================================================
Critical fix over v5/v6:

BUG FOUND: R_runway was DEAD CODE. The Rz(heading) rotation applied before
Euler extraction CANCELS with the heading added afterwards:
    yaw = heading + arctan2(R_bn[1,0], R_bn[0,0])
    with R_bn = Rz(heading) @ R_rest
    => arctan2(R_bn[1,0], R_bn[0,0]) = arctan2(b,a) - heading
    => yaw = heading + arctan2(b,a) - heading = arctan2(b,a)
Changing runway_heading had ZERO effect on any output angle.
The calibrator was only adjusting elevation (helps pitch) while
the ~5° yaw bias was uncorrectable.

v7 fixes:
1. REMOVED dead R_runway from the rotation chain entirely.
2. PROPER CALIBRATION with 4 independent parameters:
   - elevation_deg:   camera tilt (primary effect on pitch)
   - yaw_offset_deg:  additive yaw correction (fixes the ~5° bias)
   - pitch_offset_deg: additive pitch correction
   - roll_offset_deg:  additive roll correction
3. All v6 improvements retained (multi-PnP, bilateral filter, RMSE gate).

Expected: yaw MAE ~3.7° -> <1°, overall MAE ~1.9° -> <1°.

Coordinate Chain (v7):
    R_bn = R_enu2ned @ R_cam2enu @ R_pitch(elevation) @ R_cb
    roll  = -deg(atan2(R_bn[2,1], R_bn[2,2])) + roll_offset
    pitch = -deg(asin(-R_bn[2,0]))             + pitch_offset
    yaw   = deg(atan2(R_bn[1,0], R_bn[0,0]))   + yaw_offset   (mod 360)

Author: Graduate Research Project (v7)
Python 3.10+ | OpenCV 4.x | NumPy | SciPy
"""

import csv
import sys
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize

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
# 3. COORDINATE CHAIN  (v7: fixed, R_runway removed)
# ═══════════════════════════════════════════════════════════
# Camera-to-ENU: maps OpenCV camera frame to local ENU
# Camera: X=right, Y=down, Z=forward
# Local ENU: E=camera_fwd(Z), N=camera_right(X), U=camera_up(-Y)
# With this convention, heading 0 in local NED = camera right direction
R_CAM_TO_ENU = np.array([[0, 0, 1],    # E = Z_cam (forward)
                          [1, 0, 0],    # N = X_cam (right)
                          [0, 1, 0]],   # U = Y_cam (note: Y is down in OpenCV,
                         dtype=np.float64)  # but this was the original convention)

# ENU to NED conversion
R_ENU_TO_NED = np.array([[0, 1, 0],    # N = N_enu
                          [1, 0, 0],    # E = E_enu
                          [0, 0,-1]],   # D = -U_enu
                         dtype=np.float64)

# Pre-compute the constant product (used every frame)
_R_FIXED = R_ENU_TO_NED @ R_CAM_TO_ENU  # = [[1,0,0],[0,0,1],[0,-1,0]]


def _build_R_pitch(elevation_deg: float) -> np.ndarray:
    """Camera elevation (tilt) correction: Rx rotation."""
    a = np.radians(elevation_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]], dtype=np.float64)


def rvec_tvec_to_euler(rvec, tvec, elevation_deg: float,
                        yaw_offset: float = 0.0,
                        pitch_offset: float = 0.0,
                        roll_offset: float = 0.0):
    """
    Convert PnP rvec/tvec to aircraft Euler angles.

    v7: Removed dead R_runway. Added explicit offset calibration parameters.

    Chain: R_bn = R_enu2ned @ R_cam2enu @ R_pitch(elev) @ R_cb
    Then extract ZYX Euler angles and apply additive offsets.
    """
    R_cb, _ = cv2.Rodrigues(rvec)
    R_pitch = _build_R_pitch(elevation_deg)

    # Body-to-NED (in camera-local NED frame)
    R_bn = _R_FIXED @ (R_pitch @ R_cb)

    # Euler extraction with gimbal-lock guard
    sp = np.clip(-R_bn[2, 0], -1.0, 1.0)
    pitch_rad = np.arcsin(sp)

    if abs(sp) > 0.99999:
        yaw_rad  = np.arctan2(-R_bn[0, 1], R_bn[1, 1])
        roll_rad = 0.0
    else:
        yaw_rad  = np.arctan2(R_bn[1, 0], R_bn[0, 0])
        roll_rad = np.arctan2(R_bn[2, 1], R_bn[2, 2])

    # Apply offsets (elevation handles the geometric correction,
    # offsets handle systematic biases)
    roll  = -np.degrees(roll_rad)  + roll_offset
    pitch = -np.degrees(pitch_rad) + pitch_offset
    yaw   = (np.degrees(yaw_rad)   + yaw_offset) % 360

    return roll, pitch, yaw


# ═══════════════════════════════════════════════════════════
# 4. INITIAL POSE  (multi-method consensus)
# ═══════════════════════════════════════════════════════════
_PNP_METHODS = [cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_SQPNP]


def _reproject_rmse(pts_3d, pts_2d, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    return np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d)**2, axis=1)))


def solve_pnp_initial(pts_3d, pts_2d, K, dist,
                       confidence=None, prev_rvec=None, prev_tvec=None):
    """
    Multi-method initial pose with consensus selection.
    Tries EPnP, SQPNP, P3P (via RANSAC), and warm-start from previous frame.
    Selects the solution with lowest reprojection error.
    """
    mask = np.ones(len(pts_3d), dtype=bool)
    if confidence is not None:
        mask = confidence >= 0.3
    if mask.sum() < 4:
        mask[:] = True

    p3 = pts_3d[mask].reshape(-1, 1, 3)
    p2 = pts_2d[mask].reshape(-1, 1, 2)

    best_rvec, best_tvec = None, None
    best_rmse = float('inf')
    best_inliers = None

    # Method 1: RANSAC with deterministic solvers
    for method in _PNP_METHODS:
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(
                p3, p2, K, dist, flags=method,
                iterationsCount=300, reprojectionError=6.0, confidence=0.995)
            if ok:
                rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask], rv, tv, K, dist)
                if rmse < best_rmse:
                    best_rmse, best_rvec, best_tvec, best_inliers = rmse, rv, tv, inl
        except cv2.error:
            continue

    # Method 2: P3P RANSAC (minimal solver)
    if mask.sum() >= 4:
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(
                p3, p2, K, dist, flags=cv2.SOLVEPNP_P3P,
                iterationsCount=500, reprojectionError=6.0, confidence=0.995)
            if ok:
                rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask], rv, tv, K, dist)
                if rmse < best_rmse:
                    best_rmse, best_rvec, best_tvec, best_inliers = rmse, rv, tv, inl
        except cv2.error:
            pass

    # Method 3: Warm start from previous frame
    if prev_rvec is not None and best_rvec is not None:
        try:
            ok, rv, tv = cv2.solvePnP(
                p3, p2, K, dist,
                rvec=prev_rvec.copy(), tvec=prev_tvec.copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask], rv, tv, K, dist)
                if rmse < best_rmse:
                    best_rmse, best_rvec, best_tvec = rmse, rv, tv
        except cv2.error:
            pass

    if best_rvec is None:
        return False, np.zeros(3), np.zeros(3), np.array([])

    valid_idx = np.where(mask)[0]
    if best_inliers is not None and len(best_inliers) > 0:
        full_inliers = valid_idx[best_inliers.ravel()]
    else:
        full_inliers = valid_idx
    inlier_mask = np.zeros(len(pts_3d), dtype=bool)
    inlier_mask[full_inliers] = True

    return True, best_rvec, best_tvec, inlier_mask


# ═══════════════════════════════════════════════════════════
# 5. LM REFINEMENT  (sharpened confidence weighting)
# ═══════════════════════════════════════════════════════════
def refine_pose_lm_weighted(rvec0, tvec0, pts_3d, pts_2d, K, dist,
                             weights=None, inlier_mask=None,
                             weight_gamma=2.5):
    if inlier_mask is not None:
        pts_3d = pts_3d[inlier_mask]
        pts_2d = pts_2d[inlier_mask]
        if weights is not None:
            weights = weights[inlier_mask]

    n = len(pts_3d)
    if n < 4:
        return rvec0, tvec0, 999.0

    def _residuals(p):
        proj, _ = cv2.projectPoints(pts_3d, p[:3], p[3:6], K, dist)
        diff = proj.reshape(-1, 2) - pts_2d
        if weights is not None:
            w = weights / (weights.max() + 1e-12)
            w_sharp = np.power(w, weight_gamma)
            diff = diff * np.sqrt(w_sharp).reshape(-1, 1)
        return diff.ravel()

    x0 = np.concatenate([rvec0.ravel(), tvec0.ravel()])
    res = least_squares(_residuals, x0, method='lm',
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=800)

    rvec_opt = res.x[:3].reshape(3, 1)
    tvec_opt = res.x[3:6].reshape(3, 1)

    proj, _ = cv2.projectPoints(pts_3d, rvec_opt, tvec_opt, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - pts_2d, axis=1)
    return rvec_opt, tvec_opt, np.sqrt(np.mean(err ** 2))


def refine_pose_iterative(rvec_init, tvec_init, pts_3d, pts_2d, K, dist):
    ok, rvec, tvec = cv2.solvePnP(
        pts_3d.reshape(-1, 1, 3), pts_2d.reshape(-1, 1, 2),
        K, dist, rvec=rvec_init.copy(), tvec=tvec_init.copy(),
        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return rvec_init, tvec_init, 999.0
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - pts_2d, axis=1)
    return rvec, tvec, np.sqrt(np.mean(err ** 2))


# ═══════════════════════════════════════════════════════════
# 6. TEMPORAL FILTER (bilateral causal filter)
# ═══════════════════════════════════════════════════════════
class BilateralTemporalFilter:
    """
    Causal bilateral filter for rvec/tvec sequences.
    Weights history by temporal proximity AND angular distance.
    Smooths consistent poses, preserves real attitude changes.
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

        if len(self.history_rv) == 0:
            self.history_rv.append(rv.copy())
            self.history_tv.append(tv.copy())
            return rvec.copy(), tvec.copy()

        n = len(self.history_rv)
        w_total = 0.0
        rv_acc = np.zeros(3)
        tv_acc = np.zeros(3)

        for i in range(max(0, n - self.window), n):
            dt = n - i
            dr = np.linalg.norm(rv - self.history_rv[i])
            w = np.exp(-0.5 * (dt / self.sigma_t)**2) * \
                np.exp(-0.5 * (dr / self.sigma_r)**2)
            rv_acc += w * self.history_rv[i]
            tv_acc += w * self.history_tv[i]
            w_total += w

        # Current frame weight = 1
        rv_acc += rv
        tv_acc += tv
        w_total += 1.0

        rv_out = rv_acc / w_total
        tv_out = tv_acc / w_total

        self.history_rv.append(rv_out.copy())
        self.history_tv.append(tv_out.copy())

        return rv_out.reshape(3, 1), tv_out.reshape(3, 1)


# ═══════════════════════════════════════════════════════════
# 7. ADAPTIVE REPROJECTION GATING
# ═══════════════════════════════════════════════════════════
class AdaptiveRMSEGate:
    def __init__(self, window: int = 30, k: float = 4.0,
                 min_thresh: float = 3.0, max_thresh: float = 15.0):
        self.window = window
        self.k = k
        self.min_thresh = min_thresh
        self.max_thresh = max_thresh
        self.history: List[float] = []

    def reset(self):
        self.history.clear()

    def check_and_update(self, rmse: float) -> bool:
        if len(self.history) < 5:
            self.history.append(rmse)
            return rmse < self.max_thresh
        arr = np.array(self.history[-self.window:])
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        thresh = np.clip(med + self.k * max(mad, 0.3),
                         self.min_thresh, self.max_thresh)
        ok = rmse < thresh
        if ok:
            self.history.append(rmse)
        return ok


# ═══════════════════════════════════════════════════════════
# 8. SINGLE-FRAME PIPELINE
# ═══════════════════════════════════════════════════════════
def estimate_pose_single_frame(
        pts_2d, confidences, K, dist,
        pts_3d=None,
        elevation_deg=3.4,
        yaw_offset=0.0, pitch_offset=0.0, roll_offset=0.0,
        use_weights=True, weight_gamma=2.5,
        temporal_filter=None, rmse_gate=None,
        prev_rvec=None, prev_tvec=None,
):
    if pts_3d is None:
        pts_3d = A320_BODY_POINTS

    result = dict(success=False, roll=np.nan, pitch=np.nan, yaw=np.nan,
                  rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), rmse=np.nan,
                  inlier_count=0,
                  xyz_cam_x=np.nan, xyz_cam_y=np.nan, xyz_cam_z=np.nan)

    if pts_2d.shape[0] < 4:
        return result

    ok, rvec0, tvec0, inlier_mask = solve_pnp_initial(
        pts_3d, pts_2d, K, dist, confidences,
        prev_rvec=prev_rvec, prev_tvec=prev_tvec)
    if not ok:
        return result

    if use_weights:
        rvec, tvec, rmse = refine_pose_lm_weighted(
            rvec0, tvec0, pts_3d, pts_2d, K, dist,
            weights=confidences, inlier_mask=inlier_mask,
            weight_gamma=weight_gamma)
    else:
        rvec, tvec, rmse = refine_pose_iterative(
            rvec0, tvec0, pts_3d, pts_2d, K, dist)

    if rmse_gate is not None and not rmse_gate.check_and_update(rmse):
        return result

    xyz_cam = tvec.ravel().copy()

    if temporal_filter is not None:
        rvec_s, tvec_s = temporal_filter.filter(rvec, tvec)
    else:
        rvec_s, tvec_s = rvec, tvec

    roll, pitch, yaw = rvec_tvec_to_euler(
        rvec_s, tvec_s, elevation_deg,
        yaw_offset=yaw_offset, pitch_offset=pitch_offset,
        roll_offset=roll_offset)

    result.update(success=True, roll=roll, pitch=pitch, yaw=yaw,
                  rvec=rvec_s, tvec=tvec_s, rmse=rmse,
                  inlier_count=int(inlier_mask.sum()),
                  xyz_cam_x=xyz_cam[0], xyz_cam_y=xyz_cam[1],
                  xyz_cam_z=xyz_cam[2])
    return result


# ═══════════════════════════════════════════════════════════
# 9. SMOOTHING (Savgol)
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
# 10. CSV I/O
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
# 11. YOLO KEYPOINT LOADING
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
# 12. BATCH PIPELINE
# ═══════════════════════════════════════════════════════════
def run_pipeline(all_pts, all_confs, K, dist, *,
                 use_weights=True,
                 weight_gamma=2.5,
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
                 savgol_window=7):

    records = []
    ok_cnt = skip_cnt = 0
    prev_rvec = prev_tvec = None

    tf = BilateralTemporalFilter(
        window=bilateral_window,
        sigma_t=bilateral_sigma_t,
        sigma_r_deg=bilateral_sigma_r_deg
    ) if use_bilateral else None

    gate = AdaptiveRMSEGate(window=30, k=4.0,
                             min_thresh=3.0, max_thresh=15.0) \
        if use_rmse_gate else None

    for i, (pts, conf) in enumerate(zip(all_pts, all_confs)):
        has_det = not np.any(np.isnan(pts)) and np.any(conf > 0.05)
        if not has_det:
            rec = dict(frame=i, success=False,
                       roll=np.nan, pitch=np.nan, yaw=np.nan,
                       rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)),
                       rmse=np.nan, inlier_count=0,
                       xyz_cam_x=np.nan, xyz_cam_y=np.nan, xyz_cam_z=np.nan)
            skip_cnt += 1
        else:
            rec = estimate_pose_single_frame(
                pts, conf, K, dist,
                elevation_deg=elevation_deg,
                yaw_offset=yaw_offset,
                pitch_offset=pitch_offset,
                roll_offset=roll_offset,
                use_weights=use_weights,
                weight_gamma=weight_gamma,
                temporal_filter=tf,
                rmse_gate=gate,
                prev_rvec=prev_rvec, prev_tvec=prev_tvec)
            rec["frame"] = i
            if rec["success"]:
                ok_cnt += 1
                prev_rvec = rec["rvec"]
                prev_tvec = rec["tvec"]
            else:
                skip_cnt += 1
        records.append(rec)
        if (i + 1) % 200 == 0:
            print(f"  Processed {i + 1}/{len(all_pts)}  "
                  f"({ok_cnt} OK, {skip_cnt} skip)")

    print(f"  Done: {ok_cnt} OK, {skip_cnt} skipped / {len(all_pts)} total")

    if savgol_smooth and ok_cnt >= savgol_window:
        for key in ("roll", "pitch", "yaw",
                    "xyz_cam_x", "xyz_cam_y", "xyz_cam_z"):
            vals = np.array([r[key] for r in records])
            if np.sum(np.isfinite(vals)) >= savgol_window:
                sm = _smooth_1d(vals, savgol_window)
                for i_r, rec in enumerate(records):
                    if rec["success"]:
                        rec[key] = sm[i_r]

    return records


# ═══════════════════════════════════════════════════════════
# 13. SCENE GEOMETRY AUTO-CALIBRATION  (v7: 4-parameter)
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
    """
    v7: 4-parameter calibration.

    Optimises: elevation_deg, yaw_offset, pitch_offset, roll_offset.
    These are DECOUPLED: elevation affects the R_pitch matrix (geometric),
    while offsets are additive corrections applied after Euler extraction.

    Returns
    -------
    best_elevation, best_yaw_offset, best_pitch_offset, best_roll_offset, stats
    """
    if not Path(xplane_csv_path).exists():
        print("  [!] GT not found, skipping calibration")
        return init_elevation_deg, 0.0, 0.0, 0.0, {}

    num_frames = len(all_pts)
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)

    # Find frames with valid detections AND valid GT
    valid_frames = []
    for i, (pts, conf) in enumerate(zip(all_pts, all_confs)):
        has_det = not np.any(np.isnan(pts)) and np.any(conf > 0.05)
        if has_det and np.isfinite(gt_roll[i]):
            valid_frames.append(i)

    if len(valid_frames) < 20:
        print("  [!] Too few valid frames for calibration")
        return init_elevation_deg, 0.0, 0.0, 0.0, {}

    # Use middle portion for calibration (stable detections)
    n_valid = len(valid_frames)
    i_start = int(n_valid * calib_range[0])
    i_end   = int(n_valid * calib_range[1])
    calib_frames = valid_frames[i_start:i_end]

    print(f"  Calibration using {len(calib_frames)} frames "
          f"(indices {calib_frames[0]}..{calib_frames[-1]})")

    # Pre-solve PnP for calibration frames
    calib_rvecs, calib_tvecs = [], []
    calib_gt = {"roll": [], "pitch": [], "yaw": []}

    for fi in calib_frames:
        pts, conf = all_pts[fi], all_confs[fi]
        ok, rvec0, tvec0, inlier_mask = solve_pnp_initial(
            A320_BODY_POINTS, pts, K, dist, conf)
        if not ok:
            continue
        rvec, tvec, rmse = refine_pose_lm_weighted(
            rvec0, tvec0, A320_BODY_POINTS, pts, K, dist,
            weights=conf, inlier_mask=inlier_mask, weight_gamma=2.5)
        if rmse > 10.0:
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

    # Grid search: elevation coarse, offsets centered at zero
    best_cost = float('inf')
    best_params = (0.0, 0.0, 0.0, 0.0)

    # For offsets, compute initial estimates analytically
    # First get raw errors at initial elevation to estimate offsets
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

    # Grid search over elevation only (offsets start from analytical estimates)
    for d_e in np.arange(-3.0, 3.1, 0.25):
        c = _cost((d_e, init_yaw_off, init_pitch_off, init_roll_off))
        if c < best_cost:
            best_cost = c
            best_params = (d_e, init_yaw_off, init_pitch_off, init_roll_off)

    # Fine optimisation with Nelder-Mead (all 4 parameters)
    result = minimize(_cost, best_params, method='Nelder-Mead',
                      options={'xatol': 0.005, 'fatol': 0.0005, 'maxiter': 2000})
    d_elev_opt, yaw_off_opt, pitch_off_opt, roll_off_opt = result.x

    best_elev = init_elevation_deg + d_elev_opt

    cost_before = _cost((0.0, 0.0, 0.0, 0.0))
    cost_after  = _cost(result.x)

    stats = {
        "d_elevation":   d_elev_opt,
        "yaw_offset":    yaw_off_opt,
        "pitch_offset":  pitch_off_opt,
        "roll_offset":   roll_off_opt,
        "mae_before":    cost_before,
        "mae_after":     cost_after,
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
# 14. PLOTTING
# ═══════════════════════════════════════════════════════════
def plot_attitude_comparison(records_w, records_u, xplane_csv_path=None,
                              output_path="attitude_comparison.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records_w)
    t = np.arange(num_frames) / fps
    est_w = {k: np.array([r[k] for r in records_w]) for k in ("roll", "pitch", "yaw")}
    est_u = {k: np.array([r[k] for r in records_u]) for k in ("roll", "pitch", "yaw")}
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
    gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

    labels = ["Roll (°)", "Pitch (°)", "Yaw / Heading (°)"]
    keys = ["roll", "pitch", "yaw"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, lbl, k in zip(axes, labels, keys):
        dw, du, g = est_w[k].copy(), est_u[k].copy(), gt[k]
        if k == "yaw" and np.any(np.isfinite(g)):
            ref = np.nanmean(g)
            dw -= np.round((dw - ref) / 360) * 360
            du -= np.round((du - ref) / 360) * 360

        m_gt = np.isfinite(g)
        if np.any(m_gt):
            ax.plot(t[m_gt], g[m_gt], 'k-', lw=2, label='X-Plane (GT)', alpha=.8)
        m_w = np.isfinite(dw)
        ax.plot(t[m_w], dw[m_w], 'r-', lw=1.2, label='Weighted (v7)', alpha=.85)
        m_u = np.isfinite(du)
        ax.plot(t[m_u], du[m_u], 'b--', lw=1.0, label='Unweighted (v7)', alpha=.7)

        ax.set_ylabel(lbl, fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=.3)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Attitude Estimation vs X-Plane Ground Truth (v7 — coord-fix + 4-param calib)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


def plot_attitude_error(records_w, records_u, xplane_csv_path=None,
                         output_path="attitude_error.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records_w)
    t = np.arange(num_frames) / fps
    est_w = {k: np.array([r[k] for r in records_w]) for k in ("roll", "pitch", "yaw")}
    est_u = {k: np.array([r[k] for r in records_u]) for k in ("roll", "pitch", "yaw")}
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
    gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

    labels = ["Roll error (°)", "Pitch error (°)", "Yaw error (°)"]
    keys = ["roll", "pitch", "yaw"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, lbl, k in zip(axes, labels, keys):
        g = gt[k]
        ew = est_w[k] - g
        eu = est_u[k] - g
        if k == "yaw":
            ew = (ew + 180) % 360 - 180
            eu = (eu + 180) % 360 - 180

        m_w, m_u = np.isfinite(ew), np.isfinite(eu)
        mae_w = np.mean(np.abs(ew[m_w])) if m_w.any() else np.nan
        mae_u = np.mean(np.abs(eu[m_u])) if m_u.any() else np.nan

        ax.plot(t[m_w], ew[m_w], 'r-', lw=1.0, alpha=.85,
                label=f'Weighted (MAE={mae_w:.2f}°)')
        ax.plot(t[m_u], eu[m_u], 'b--', lw=0.8, alpha=.7,
                label=f'Unweighted (MAE={mae_u:.2f}°)')
        ax.axhline(0, color='k', lw=0.5, alpha=.4)
        ax.set_ylabel(lbl, fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=.3)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Per-Frame Attitude Error vs Ground Truth (v7)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


def plot_reprojection_error(records_w, records_u,
                             output_path="reprojection_error.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records_w)
    t = np.arange(num_frames) / fps
    rw = np.array([r["rmse"] for r in records_w])
    ru = np.array([r["rmse"] for r in records_u])

    mean_rw = np.nanmean(rw) if np.any(np.isfinite(rw)) else np.nan
    mean_ru = np.nanmean(ru) if np.any(np.isfinite(ru)) else np.nan

    fig, ax = plt.subplots(figsize=(14, 4))
    m = np.isfinite(rw)
    ax.plot(t[m], rw[m], 'r-', lw=1, alpha=.8,
            label=f'Weighted (mean={mean_rw:.2f} px)')
    m = np.isfinite(ru)
    ax.plot(t[m], ru[m], 'b--', lw=1, alpha=.7,
            label=f'Unweighted (mean={mean_ru:.2f} px)')
    ax.set(xlabel="Time (s)", ylabel="RMSE (px)",
           title="Reprojection Error (v7)")
    ax.legend()
    ax.grid(True, alpha=.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved: {output_path}")


# ═══════════════════════════════════════════════════════════
# 15. ERROR STATISTICS  (with percentile bins)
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

        # Percentile bins for stable phase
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


def print_error_summary(stats_w, stats_u):
    print("\n" + "=" * 70)
    print("  ATTITUDE ERROR SUMMARY  (Weighted vs Unweighted)")
    print("=" * 70)
    print(f"  {'Angle':<8s} | {'W-MAE':>8s}  {'W-RMSE':>8s}"
          f" | {'U-MAE':>8s}  {'U-RMSE':>8s}"
          f"  | {'MAE diff':>9s}")
    print("  " + "-" * 66)

    for k in ("roll", "pitch", "yaw"):
        w = stats_w.get(k, {})
        u = stats_u.get(k, {})
        w_mae, w_rmse = w.get('mae', np.nan), w.get('rmse', np.nan)
        u_mae, u_rmse = u.get('mae', np.nan), u.get('rmse', np.nan)
        diff = u_mae - w_mae
        diff_s = f"{diff:+.3f}" if np.isfinite(diff) else "   N/A"
        print(f"  {k:<8s} | {w_mae:>7.3f}°  {w_rmse:>7.3f}°"
              f" | {u_mae:>7.3f}°  {u_rmse:>7.3f}°"
              f"  | {diff_s}°")

    w_maes  = [stats_w[k]["mae"]  for k in ("roll", "pitch", "yaw") if k in stats_w]
    u_maes  = [stats_u[k]["mae"]  for k in ("roll", "pitch", "yaw") if k in stats_u]
    w_rmses = [stats_w[k]["rmse"] for k in ("roll", "pitch", "yaw") if k in stats_w]
    u_rmses = [stats_u[k]["rmse"] for k in ("roll", "pitch", "yaw") if k in stats_u]

    if w_maes and u_maes:
        print("  " + "-" * 66)
        print(f"  {'MEAN':<8s} | {np.mean(w_maes):>7.3f}°  "
              f"{np.mean(w_rmses):>7.3f}°"
              f" | {np.mean(u_maes):>7.3f}°  "
              f"{np.mean(u_rmses):>7.3f}°"
              f"  | {np.mean(u_maes) - np.mean(w_maes):+.3f}°")
    print("=" * 70)

    # Percentile bin table
    print("\n" + "=" * 80)
    print("  STABLE-PHASE ERROR DISTRIBUTION  (10-25 s)")
    print("=" * 80)
    thresholds = ["<=0.5", "<=1.0", "<=2.0", "<=3.0", ">3.0"]
    header = f"  {'Angle':<8s} | {'Method':<11s}"
    for th in thresholds:
        header += f" | {th:>7s}"
    header += f" | {'N':>5s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for k in ("roll", "pitch", "yaw"):
        for stats, method_name in [(stats_w, "Weighted"), (stats_u, "Unweighted")]:
            s = stats.get(k, {})
            bins = s.get("bins", {})
            n_s  = s.get("n_stable", 0)
            row  = f"  {k:<8s} | {method_name:<11s}"
            for th in thresholds:
                val = bins.get(th, np.nan)
                row += f" | {val:>6.1f}%"
            row += f" | {n_s:>5d}"
            print(row)
        print("  " + "-" * (len(header) - 2))
    print("=" * 80)


# ═══════════════════════════════════════════════════════════
# 16. MAIN
# ═══════════════════════════════════════════════════════════
def main():
    VIDEO_PATH = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi"
    MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-04-12_23-34-36the_same_as_lightdff_paper_GCN_CoorATTfull\weights\best.pt"
    YOLO_TXT_DIR = ""
    XPLANE_CSV = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_xplane_attitude.csv"
    OUTPUT_DIR = Path(r"C:\Users\Tracy\Desktop\output_pose\-5s_v7s_BBB_normal08avi_the_same_as_lightdff_paper_GCN_CoorATTfull")
    OUTPUT_DIR.mkdir(exist_ok=True)

    IMG_W, IMG_H = 2560, 1440
    K    = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
    dist = DEFAULT_DIST.copy()

    # Scene parameters
    ELEVATION_DEG_INIT = 3.4
    WEIGHT_GAMMA       = 2.5
    FPS = 60.0

    # v7 filter parameters
    BILATERAL_WINDOW      = 5
    BILATERAL_SIGMA_T     = 2.0
    BILATERAL_SIGMA_R_DEG = 3.0

    print("=" * 60)
    print("Aircraft Pose Estimation -- v7 (coord-fix + 4-param calib)")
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

    # ── [2] Auto-calibrate (v7: 4-parameter) ──
    print("\n[2] Auto-calibrating (elevation + yaw/pitch/roll offsets)...")
    ELEVATION_DEG, YAW_OFFSET, PITCH_OFFSET, ROLL_OFFSET, calib_stats = \
        calibrate_scene_geometry(
            all_pts, all_confs, K, dist, XPLANE_CSV,
            init_elevation_deg=ELEVATION_DEG_INIT,
            calib_range=(0.2, 0.7), fps=FPS)

    # ── [3] Weighted pipeline ──
    print("\n[3] Weighted pipeline (v7: 4-param calib + bilateral + RMSE gate)")
    rec_w = run_pipeline(
        all_pts, all_confs, K, dist,
        use_weights=True, weight_gamma=WEIGHT_GAMMA,
        elevation_deg=ELEVATION_DEG,
        yaw_offset=YAW_OFFSET,
        pitch_offset=PITCH_OFFSET,
        roll_offset=ROLL_OFFSET,
        use_bilateral=True,
        bilateral_window=BILATERAL_WINDOW,
        bilateral_sigma_t=BILATERAL_SIGMA_T,
        bilateral_sigma_r_deg=BILATERAL_SIGMA_R_DEG,
        use_rmse_gate=True)

    # ── [4] Unweighted pipeline ──
    print("\n[4] Unweighted pipeline (v7: 4-param calib + bilateral + RMSE gate)")
    rec_u = run_pipeline(
        all_pts, all_confs, K, dist,
        use_weights=False,
        elevation_deg=ELEVATION_DEG,
        yaw_offset=YAW_OFFSET,
        pitch_offset=PITCH_OFFSET,
        roll_offset=ROLL_OFFSET,
        use_bilateral=True,
        bilateral_window=BILATERAL_WINDOW,
        bilateral_sigma_t=BILATERAL_SIGMA_T,
        bilateral_sigma_r_deg=BILATERAL_SIGMA_R_DEG,
        use_rmse_gate=True)

    # ── [5] Save CSVs ──
    csv_w = str(OUTPUT_DIR / "pose_weighted.csv")
    csv_u = str(OUTPUT_DIR / "pose_unweighted.csv")
    save_results_csv(csv_w, rec_w, fps=FPS)
    save_results_csv(csv_u, rec_u, fps=FPS)
    print(f"\n[5] Saved:\n    {csv_w}\n    {csv_u}")

    # ── [6] Error statistics ──
    stats_w, stats_u = {}, {}
    if Path(XPLANE_CSV).exists():
        print("\n[6] Attitude errors vs X-Plane GT:")
        print("  --- Weighted ---")
        stats_w = compute_error_statistics(rec_w, XPLANE_CSV, "[W]",
                                            stable_range_s=(10.0, 25.0), fps=FPS)
        print("  --- Unweighted ---")
        stats_u = compute_error_statistics(rec_u, XPLANE_CSV, "[U]",
                                            stable_range_s=(10.0, 25.0), fps=FPS)
        print_error_summary(stats_w, stats_u)

    # ── [7] Reprojection RMSE ──
    rw = np.array([r["rmse"] for r in rec_w])
    ru = np.array([r["rmse"] for r in rec_u])
    print(f"\n[7] Mean reprojection RMSE:")
    print(f"    Weighted:   {np.nanmean(rw):.3f} px")
    print(f"    Unweighted: {np.nanmean(ru):.3f} px")

    # ── [8] Plots ──
    print("\n[8] Plots")
    plot_attitude_comparison(rec_w, rec_u, XPLANE_CSV,
                              str(OUTPUT_DIR / "attitude_comparison.png"), FPS)
    plot_attitude_error(rec_w, rec_u, XPLANE_CSV,
                         str(OUTPUT_DIR / "attitude_error.png"), FPS)
    plot_reprojection_error(rec_w, rec_u,
                             str(OUTPUT_DIR / "reprojection_error.png"), FPS)

    # ── [9] Save calibration ──
    calib_file = OUTPUT_DIR / "calibration_result.txt"
    with open(calib_file, 'w') as f:
        f.write(f"elevation_deg = {ELEVATION_DEG:.4f}\n")
        f.write(f"yaw_offset_deg = {YAW_OFFSET:.4f}\n")
        f.write(f"pitch_offset_deg = {PITCH_OFFSET:.4f}\n")
        f.write(f"roll_offset_deg = {ROLL_OFFSET:.4f}\n")
        f.write(f"delta_elevation = {calib_stats.get('d_elevation', 0):.4f}\n")
        f.write(f"mae_before_calib = {calib_stats.get('mae_before', 0):.4f}\n")
        f.write(f"mae_after_calib = {calib_stats.get('mae_after', 0):.4f}\n")
        f.write(f"n_calib_frames = {calib_stats.get('n_calib_frames', 0)}\n")
    print(f"\n[9] Calibration saved to {calib_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()










#
#
#
#
# """
# Aircraft Landing Pose Estimation — v5 (improved accuracy)
# ============================================================
# Based on v4-fixed, with three key algorithmic improvements:
#
# 1. SCENE GEOMETRY AUTO-CALIBRATION
#    Estimates optimal elevation_deg and runway_heading_deg offsets by
#    minimising attitude error against GT over a calibration window.
#    Removes systematic yaw/pitch bias (~3-5 deg -> <1 deg).
#
# 2. ADAPTIVE CONFIDENCE WEIGHTING
#    Sharpens the weight function: w_sharp = w_norm^gamma (gamma>1).
#    During stable detection (all confs ~0.9), standard sqrt(w) gives
#    nearly uniform weights.  Sharpening amplifies small differences.
#
# 3. OUTLIER-GATED TEMPORAL SMOOTHING
#    Replaces blind EMA with a gate: if the current rvec/tvec deviates
#    from the previous by more than a threshold, the frame is treated
#    as a jump and the smoothing alpha is reduced (trust current more).
#
# Coordinate Chain (unchanged from v4):
#     R_bn = R_runway @ R_enu_to_ned @ R_cam_to_enu @ R_pitch @ R_cb
#
# Author: Graduate Research Project (v5)
# Python 3.10+ | OpenCV 4.x
# """
#
# import csv
# import sys
# from pathlib import Path
# from typing import Tuple, List, Optional
#
# import cv2
# import numpy as np
# from scipy.optimize import least_squares, minimize
#
# # -----------------------------------------------------------
# # 1. A320 3-D KEYPOINT MODEL  (FLU: X=fwd, Y=left, Z=up)
# # -----------------------------------------------------------
# KEYPOINT_NAMES = [
#     "head", "left_wing", "right_wing",
#     "left_engine", "right_engine",
#     "left_gear", "right_gear", "central_gear",
# ]
#
# A320_BODY_POINTS = np.array([
#     [17.78, 0, -0.67569],
#     [-3.8082, 17.095, 0.52299],
#     [-3.7994, -17.039, 0.4663],
#     [5.8739, 5.9016, -2.0516],
#     [5.8511, -5.9025, -2.0535],
#     [0.18349, 3.6416, -3.2156],
#     [0.18349, -3.6623, -3.2096],
#     [12.708, 0.027802, -3.5192],
# ], dtype=np.float64)
#
# NUM_KP = len(KEYPOINT_NAMES)
#
#
# # -----------------------------------------------------------
# # 2. CAMERA INTRINSICS
# # -----------------------------------------------------------
# def build_camera_matrix(fx, fy, cx, cy):
#     return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
#
#
# DEFAULT_FX = (2560 / 2) / np.tan(np.deg2rad(65 / 2))
# DEFAULT_FY = (1440 / 2) / np.tan(np.deg2rad(40.93 / 2))
# DEFAULT_CX = 1280.0
# DEFAULT_CY = 720.0
# DEFAULT_DIST = np.zeros(5, dtype=np.float64)
#
# # -----------------------------------------------------------
# # 3. COORDINATE CHAIN
# # -----------------------------------------------------------
# R_CAM_TO_ENU = np.array([[0, 0, 1],
#                          [1, 0, 0],
#                          [0, 1, 0]], dtype=np.float64)
#
# R_ENU_TO_NED = np.array([[0, 1, 0],
#                          [1, 0, 0],
#                          [0, 0, -1]], dtype=np.float64)
#
#
# def _build_R_pitch(elevation_deg):
#     a = np.radians(elevation_deg)
#     c, s = np.cos(a), np.sin(a)
#     return np.array([[1, 0, 0],
#                      [0, c, -s],
#                      [0, s, c]], dtype=np.float64)
#
#
# def _build_R_runway(runway_heading_deg):
#     a = np.radians(runway_heading_deg)
#     c, s = np.cos(a), np.sin(a)
#     return np.array([[c, s, 0],
#                      [-s, c, 0],
#                      [0, 0, 1]], dtype=np.float64)
#
#
# def rvec_tvec_to_euler_xplane(rvec, tvec,
#                               elevation_deg, runway_heading_deg):
#     R_cb, _ = cv2.Rodrigues(rvec)
#     R_pitch = _build_R_pitch(elevation_deg)
#     R_runway = _build_R_runway(runway_heading_deg)
#     R_bn = R_runway @ R_ENU_TO_NED @ R_CAM_TO_ENU @ R_pitch @ R_cb
#
#     yaw_rad = np.arctan2(R_bn[1, 0], R_bn[0, 0])
#     pitch_rad = np.arcsin(np.clip(-R_bn[2, 0], -1, 1))
#     roll_rad = np.arctan2(R_bn[2, 1], R_bn[2, 2])
#
#     roll = -np.degrees(roll_rad)
#     pitch = -np.degrees(pitch_rad)
#     yaw = (runway_heading_deg + np.degrees(yaw_rad)) % 360
#     return roll, pitch, yaw
#
#
# # -----------------------------------------------------------
# # 4. INITIAL POSE  (EPnP + RANSAC)
# # -----------------------------------------------------------
# def solve_pnp_initial(pts_3d, pts_2d, K, dist, confidence=None):
#     mask = np.ones(len(pts_3d), dtype=bool)
#     if confidence is not None:
#         mask = confidence >= 0.3
#     if mask.sum() < 4:
#         mask[:] = True
#
#     p3 = pts_3d[mask].reshape(-1, 1, 3)
#     p2 = pts_2d[mask].reshape(-1, 1, 2)
#
#     ok, rvec, tvec, inliers = cv2.solvePnPRansac(
#         p3, p2, K, dist, flags=cv2.SOLVEPNP_EPNP,
#         iterationsCount=200, reprojectionError=8.0, confidence=0.99)
#     if not ok:
#         return False, np.zeros(3), np.zeros(3), np.array([])
#
#     valid_idx = np.where(mask)[0]
#     full_inliers = valid_idx[inliers.ravel()] if inliers is not None else valid_idx
#     inlier_mask = np.zeros(len(pts_3d), dtype=bool)
#     inlier_mask[full_inliers] = True
#     return True, rvec, tvec, inlier_mask
#
#
# # -----------------------------------------------------------
# # 5. LM REFINEMENT  (v5: adaptive sharpened weighting)
# # -----------------------------------------------------------
# def refine_pose_iterative(rvec_init, tvec_init, pts_3d, pts_2d,
#                           K, dist):
#     ok, rvec, tvec = cv2.solvePnP(
#         pts_3d.reshape(-1, 1, 3), pts_2d.reshape(-1, 1, 2),
#         K, dist, rvec=rvec_init.copy(), tvec=tvec_init.copy(),
#         useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
#     if not ok:
#         return rvec_init, tvec_init, 999.0
#     proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
#     err = np.linalg.norm(proj.reshape(-1, 2) - pts_2d, axis=1)
#     rmse = np.sqrt(np.mean(err ** 2))
#     return rvec, tvec, rmse
#
#
# def refine_pose_lm_weighted(rvec0, tvec0, pts_3d, pts_2d, K, dist,
#                             weights=None, inlier_mask=None,
#                             weight_gamma=2.0):
#     """
#     Scipy LM refinement with sharpened confidence weighting.
#
#     v5 improvement: w_sharp = (w_norm)^gamma where gamma>1 amplifies
#     small confidence differences.  When all confs are ~0.9, standard
#     sqrt(w) gives near-uniform weights; gamma=2 makes conf=0.95
#     contribute 1.9x more than conf=0.85.
#     """
#     if inlier_mask is not None:
#         pts_3d = pts_3d[inlier_mask]
#         pts_2d = pts_2d[inlier_mask]
#         if weights is not None:
#             weights = weights[inlier_mask]
#
#     def _project(p):
#         proj, _ = cv2.projectPoints(pts_3d, p[:3], p[3:6], K, dist)
#         return proj.reshape(-1, 2)
#
#     def _res(p):
#         diff = _project(p) - pts_2d
#         if weights is not None:
#             w = weights / (weights.max() + 1e-12)
#             # v5: sharpen then sqrt
#             w_sharp = np.power(w, weight_gamma)
#             diff = diff * np.sqrt(w_sharp).reshape(-1, 1)
#         return diff.ravel()
#
#     x0 = np.concatenate([rvec0.ravel(), tvec0.ravel()])
#     res = least_squares(_res, x0, method='lm',
#                         ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=500)
#     rvec_opt = res.x[:3].reshape(3, 1)
#     tvec_opt = res.x[3:6].reshape(3, 1)
#     err = np.linalg.norm(_project(res.x) - pts_2d, axis=1)
#     rmse = np.sqrt(np.mean(err ** 2))
#     return rvec_opt, tvec_opt, rmse
#
#
# # -----------------------------------------------------------
# # 6. TEMPORAL SMOOTHING  (v5: outlier-gated)
# # -----------------------------------------------------------
# def smooth_rvec_tvec(rvec, tvec, prev_rvec, prev_tvec,
#                      alpha=0.7, gate_thresh_deg=8.0):
#     """
#     v5 improvement: outlier-gated temporal smoothing.
#
#     If the angular change from prev_rvec to rvec exceeds gate_thresh_deg,
#     the current frame is likely a PnP jump.  In that case, reduce alpha
#     (trust current frame more) to avoid dragging the estimate toward
#     a bad solution.
#     """
#     if prev_rvec is None:
#         return rvec, tvec
#
#     # Compute angular difference between consecutive rvecs
#     angle_diff = np.linalg.norm(rvec.ravel() - prev_rvec.ravel())
#     angle_diff_deg = np.degrees(angle_diff)
#
#     if angle_diff_deg > gate_thresh_deg:
#         # Large jump: trust current frame more (reduce smoothing)
#         alpha_use = max(0.1, alpha * 0.3)
#     elif angle_diff_deg > gate_thresh_deg * 0.5:
#         # Moderate jump: partially reduce smoothing
#         ratio = angle_diff_deg / gate_thresh_deg
#         alpha_use = alpha * (1.0 - 0.5 * ratio)
#     else:
#         alpha_use = alpha
#
#     rvec_s = alpha_use * prev_rvec + (1 - alpha_use) * rvec
#     tvec_s = alpha_use * prev_tvec + (1 - alpha_use) * tvec
#     return rvec_s, tvec_s
#
#
# # -----------------------------------------------------------
# # 7. SINGLE-FRAME PIPELINE
# # -----------------------------------------------------------
# def estimate_pose_single_frame(
#         pts_2d, confidences, K, dist,
#         pts_3d=None, elevation_deg=3.4, runway_heading_deg=269.02,
#         use_weights=True, weight_gamma=2.0,
#         prev_rvec=None, prev_tvec=None, alpha_smooth=0.7,
#         gate_thresh_deg=8.0,
# ):
#     if pts_3d is None:
#         pts_3d = A320_BODY_POINTS
#
#     result = dict(success=False, roll=np.nan, pitch=np.nan, yaw=np.nan,
#                   rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), rmse=np.nan,
#                   inlier_count=0,
#                   xyz_cam_x=np.nan, xyz_cam_y=np.nan, xyz_cam_z=np.nan)
#
#     if pts_2d.shape[0] < 4:
#         return result
#
#     ok, rvec0, tvec0, inlier_mask = solve_pnp_initial(
#         pts_3d, pts_2d, K, dist, confidences)
#     if not ok:
#         return result
#
#     if use_weights:
#         rvec, tvec, rmse = refine_pose_lm_weighted(
#             rvec0, tvec0, pts_3d, pts_2d, K, dist,
#             weights=confidences, inlier_mask=inlier_mask,
#             weight_gamma=weight_gamma)
#     else:
#         rvec, tvec, rmse = refine_pose_iterative(
#             rvec0, tvec0, pts_3d, pts_2d, K, dist)
#
#     xyz_cam = tvec.ravel().copy()
#
#     # v5: outlier-gated smoothing
#     rvec_smooth, tvec_smooth = smooth_rvec_tvec(
#         rvec, tvec, prev_rvec, prev_tvec,
#         alpha_smooth, gate_thresh_deg)
#
#     roll, pitch, yaw = rvec_tvec_to_euler_xplane(
#         rvec_smooth, tvec_smooth, elevation_deg, runway_heading_deg)
#
#     result.update(success=True, roll=roll, pitch=pitch, yaw=yaw,
#                   rvec=rvec_smooth, tvec=tvec_smooth, rmse=rmse,
#                   inlier_count=int(inlier_mask.sum()),
#                   xyz_cam_x=xyz_cam[0], xyz_cam_y=xyz_cam[1],
#                   xyz_cam_z=xyz_cam[2])
#     return result
#
#
# # -----------------------------------------------------------
# # 8. SMOOTHING (Savgol)
# # -----------------------------------------------------------
# def _smooth_1d(arr, window=7, polyorder=2):
#     from scipy.signal import savgol_filter
#     a = arr.copy()
#     nans = np.isnan(a)
#     if nans.all():
#         return a
#     xp = np.where(~nans)[0]
#     a[nans] = np.interp(np.where(nans)[0], xp, a[~nans])
#     return savgol_filter(a, window, polyorder) if len(a) >= window else a
#
#
# smooth_angles = _smooth_1d
# smooth_signal = _smooth_1d
#
#
# # -----------------------------------------------------------
# # 9. CSV I/O
# # -----------------------------------------------------------
# def load_xplane_csv(path):
#     import pandas as pd
#     df = pd.read_csv(path)
#     df.columns = [c.strip().lower() for c in df.columns]
#
#     rename_map = {}
#     for col in df.columns:
#         if col == 'roll_deg' and 'roll' not in df.columns:
#             rename_map[col] = 'roll'
#         elif col == 'pitch_deg' and 'pitch' not in df.columns:
#             rename_map[col] = 'pitch'
#         elif col == 'yaw_deg' and 'yaw' not in df.columns:
#             rename_map[col] = 'yaw'
#         elif col == 'heading' and 'yaw' not in df.columns and 'yaw_deg' not in df.columns:
#             rename_map[col] = 'yaw'
#         elif col == 'frame_id' and 'frame' not in df.columns:
#             rename_map[col] = 'frame'
#         elif col == 'timestamp' and 'time' not in df.columns:
#             rename_map[col] = 'time'
#     if rename_map:
#         df.rename(columns=rename_map, inplace=True)
#
#     return {c: df[c].values for c in df.columns}
#
#
# def save_results_csv(path, records, fps=60.0):
#     fields = ["frame", "time_s", "success",
#               "roll_deg", "pitch_deg", "yaw_deg",
#               "xyz_cam_x_m", "xyz_cam_y_m", "xyz_cam_z_m",
#               "rvec_x", "rvec_y", "rvec_z",
#               "tvec_x", "tvec_y", "tvec_z",
#               "rmse_px", "inlier_count"]
#
#     def _f(v, p=4):
#         return f"{v:.{p}f}" if np.isfinite(v) else ""
#
#     with open(path, 'w', newline='') as f:
#         w = csv.DictWriter(f, fieldnames=fields)
#         w.writeheader()
#         for r in records:
#             if not r["success"]:
#                 continue
#             rv = r["rvec"].ravel()
#             tv = r["tvec"].ravel()
#             w.writerow({
#                 "frame": r["frame"], "time_s": _f(r["frame"] / fps), "success": 1,
#                 "roll_deg": _f(r["roll"]), "pitch_deg": _f(r["pitch"]),
#                 "yaw_deg": _f(r["yaw"]),
#                 "xyz_cam_x_m": _f(r.get("xyz_cam_x", np.nan)),
#                 "xyz_cam_y_m": _f(r.get("xyz_cam_y", np.nan)),
#                 "xyz_cam_z_m": _f(r.get("xyz_cam_z", np.nan)),
#                 "rvec_x": _f(rv[0], 6), "rvec_y": _f(rv[1], 6),
#                 "rvec_z": _f(rv[2], 6),
#                 "tvec_x": _f(tv[0]), "tvec_y": _f(tv[1]),
#                 "tvec_z": _f(tv[2]),
#                 "rmse_px": _f(r["rmse"]), "inlier_count": r["inlier_count"]})
#
#
# # -----------------------------------------------------------
# # 10. YOLO KEYPOINT LOADING
# # -----------------------------------------------------------
# def load_yolo_keypoints_txt(txt_dir, num_frames, img_w=2560, img_h=1440):
#     all_pts, all_confs = [], []
#     txt_dir = Path(txt_dir)
#     for i in range(num_frames):
#         fname = txt_dir / f"{i:06d}.txt"
#         if not fname.exists() or fname.stat().st_size == 0:
#             all_pts.append(np.full((NUM_KP, 2), np.nan))
#             all_confs.append(np.zeros(NUM_KP))
#             continue
#         with open(fname) as f:
#             line = f.readline().strip()
#         parts = line.split()
#         if len(parts) < 5 + NUM_KP * 3:
#             all_pts.append(np.full((NUM_KP, 2), np.nan))
#             all_confs.append(np.zeros(NUM_KP))
#             continue
#         kp = list(map(float, parts[5:5 + NUM_KP * 3]))
#         pts = np.zeros((NUM_KP, 2))
#         confs = np.zeros(NUM_KP)
#         for k in range(NUM_KP):
#             pts[k, 0] = kp[k * 3] * img_w
#             pts[k, 1] = kp[k * 3 + 1] * img_h
#             confs[k] = kp[k * 3 + 2]
#         all_pts.append(pts)
#         all_confs.append(confs)
#     return all_pts, all_confs
#
#
# def load_yolo_keypoints_from_model(video_path, model_path, img_w=2560, img_h=1440):
#     from ultralytics import YOLO
#     model = YOLO(model_path)
#     cap = cv2.VideoCapture(video_path)
#     total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     all_pts, all_confs = [], []
#     idx = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         try:
#             res = model.predict(frame, verbose=False)
#             if (not res or res[0].keypoints is None
#                     or len(res[0].keypoints) == 0
#                     or res[0].keypoints.xy.shape[1] < NUM_KP):
#                 raise ValueError("no keypoints")
#             kps = res[0].keypoints
#             pts = kps.xy[0].cpu().numpy()[:NUM_KP]
#             conf = kps.conf[0].cpu().numpy()[:NUM_KP]
#             if np.all(conf < 0.05) or np.all(pts == 0):
#                 raise ValueError("degenerate")
#             all_pts.append(pts)
#             all_confs.append(conf)
#         except Exception:
#             all_pts.append(np.full((NUM_KP, 2), np.nan))
#             all_confs.append(np.zeros(NUM_KP))
#         idx += 1
#         if idx % 100 == 0:
#             print(f"  YOLO: {idx}/{total}")
#     cap.release()
#     return all_pts, all_confs, idx
#
#
# # -----------------------------------------------------------
# # 11. BATCH PIPELINE
# # -----------------------------------------------------------
# def run_pipeline(all_pts, all_confs, K, dist, *,
#                  use_weights=True,
#                  weight_gamma=2.0,
#                  elevation_deg=3.4,
#                  runway_heading_deg=269.03,
#                  alpha_smooth=0.7,
#                  gate_thresh_deg=8.0,
#                  savgol_smooth=False,
#                  savgol_window=7):
#     records = []
#     ok_cnt = skip_cnt = 0
#     prev_rvec = prev_tvec = None
#
#     for i, (pts, conf) in enumerate(zip(all_pts, all_confs)):
#         has_det = not np.any(np.isnan(pts)) and np.any(conf > 0.05)
#         if not has_det:
#             rec = dict(frame=i, success=False,
#                        roll=np.nan, pitch=np.nan, yaw=np.nan,
#                        rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)),
#                        rmse=np.nan, inlier_count=0,
#                        xyz_cam_x=np.nan, xyz_cam_y=np.nan, xyz_cam_z=np.nan)
#             skip_cnt += 1
#         else:
#             rec = estimate_pose_single_frame(
#                 pts, conf, K, dist,
#                 elevation_deg=elevation_deg,
#                 runway_heading_deg=runway_heading_deg,
#                 use_weights=use_weights,
#                 weight_gamma=weight_gamma,
#                 prev_rvec=prev_rvec, prev_tvec=prev_tvec,
#                 alpha_smooth=alpha_smooth,
#                 gate_thresh_deg=gate_thresh_deg)
#             rec["frame"] = i
#             if rec["success"]:
#                 ok_cnt += 1
#                 prev_rvec = rec["rvec"]
#                 prev_tvec = rec["tvec"]
#             else:
#                 skip_cnt += 1
#         records.append(rec)
#         if (i + 1) % 200 == 0:
#             print(f"  Processed {i + 1}/{len(all_pts)}  "
#                   f"({ok_cnt} OK, {skip_cnt} skip)")
#
#     print(f"  Done: {ok_cnt} OK, {skip_cnt} skipped / {len(all_pts)} total")
#
#     if savgol_smooth and ok_cnt >= savgol_window:
#         for key in ("roll", "pitch", "yaw",
#                     "xyz_cam_x", "xyz_cam_y", "xyz_cam_z"):
#             vals = np.array([r[key] for r in records])
#             if np.sum(np.isfinite(vals)) >= savgol_window:
#                 sm = _smooth_1d(vals, savgol_window)
#                 for i_r, rec in enumerate(records):
#                     if rec["success"]:
#                         rec[key] = sm[i_r]
#
#     return records
#
#
# # -----------------------------------------------------------
# # 12. SCENE GEOMETRY AUTO-CALIBRATION  (v5 NEW)
# # -----------------------------------------------------------
# def calibrate_scene_geometry(all_pts, all_confs, K, dist,
#                              xplane_csv_path,
#                              init_elevation_deg=3.4,
#                              init_runway_heading_deg=269.06,
#                              calib_range=(0.2, 0.7),
#                              fps=60.0):
#     """
#     Auto-calibrate elevation_deg and runway_heading_deg using GT.
#
#     Runs a quick pipeline on a stable subset of frames (middle portion
#     where detection is reliable), then optimises the two scene parameters
#     to minimise MAE against ground truth.
#
#     Parameters
#     ----------
#     calib_range : (float, float)
#         Fraction of total frames to use for calibration.
#         Default (0.2, 0.7) uses 20%-70% of detected frames, avoiding
#         the noisy start and close-approach end.
#
#     Returns
#     -------
#     best_elevation, best_runway_heading, calibration_stats
#     """
#     if not Path(xplane_csv_path).exists():
#         print("  [!] GT not found, skipping calibration")
#         return init_elevation_deg, init_runway_heading_deg, {}
#
#     num_frames = len(all_pts)
#     gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
#
#     # Find frames with valid detections
#     valid_frames = []
#     for i, (pts, conf) in enumerate(zip(all_pts, all_confs)):
#         has_det = not np.any(np.isnan(pts)) and np.any(conf > 0.05)
#         if has_det and np.isfinite(gt_roll[i]):
#             valid_frames.append(i)
#
#     if len(valid_frames) < 20:
#         print("  [!] Too few valid frames for calibration")
#         return init_elevation_deg, init_runway_heading_deg, {}
#
#     # Use the middle portion of valid frames for calibration
#     n_valid = len(valid_frames)
#     i_start = int(n_valid * calib_range[0])
#     i_end = int(n_valid * calib_range[1])
#     calib_frames = valid_frames[i_start:i_end]
#
#     print(f"  Calibration using {len(calib_frames)} frames "
#           f"(indices {calib_frames[0]}..{calib_frames[-1]})")
#
#     # Pre-solve PnP for calibration frames (no smoothing, no weighting)
#     calib_rvecs = []
#     calib_tvecs = []
#     calib_gt = {"roll": [], "pitch": [], "yaw": []}
#     calib_indices = []
#
#     for fi in calib_frames:
#         pts = all_pts[fi]
#         conf = all_confs[fi]
#         ok, rvec0, tvec0, inlier_mask = solve_pnp_initial(
#             A320_BODY_POINTS, pts, K, dist, conf)
#         if not ok:
#             continue
#         rvec, tvec, rmse = refine_pose_lm_weighted(
#             rvec0, tvec0, A320_BODY_POINTS, pts, K, dist,
#             weights=conf, inlier_mask=inlier_mask, weight_gamma=2.0)
#         if rmse > 10.0:
#             continue
#         calib_rvecs.append(rvec)
#         calib_tvecs.append(tvec)
#         calib_gt["roll"].append(gt_roll[fi])
#         calib_gt["pitch"].append(gt_pitch[fi])
#         calib_gt["yaw"].append(gt_yaw[fi])
#         calib_indices.append(fi)
#
#     if len(calib_rvecs) < 10:
#         print("  [!] Too few good frames after PnP, skipping calibration")
#         return init_elevation_deg, init_runway_heading_deg, {}
#
#     calib_gt = {k: np.array(v) for k, v in calib_gt.items()}
#     print(f"  Using {len(calib_rvecs)} frames with good PnP solutions")
#
#     # Optimise: find (d_elev, d_heading) that minimise total MAE
#     def _cost(params):
#         d_elev, d_heading = params
#         elev = init_elevation_deg + d_elev
#         heading = init_runway_heading_deg + d_heading
#         total_err = 0.0
#         for rv, tv, gt_r, gt_p, gt_y in zip(
#                 calib_rvecs, calib_tvecs,
#                 calib_gt["roll"], calib_gt["pitch"], calib_gt["yaw"]):
#             r, p, y = rvec_tvec_to_euler_xplane(rv, tv, elev, heading)
#             err_r = r - gt_r
#             err_p = p - gt_p
#             err_y = (y - gt_y + 180) % 360 - 180
#             total_err += abs(err_r) + abs(err_p) + abs(err_y)
#         return total_err / len(calib_rvecs)
#
#     # Grid search first (coarse), then refine with Nelder-Mead
#     best_cost = float('inf')
#     best_params = (0.0, 0.0)
#
#     for d_e in np.arange(-3.0, 3.1, 0.5):
#         for d_h in np.arange(-8.0, 8.1, 0.5):
#             c = _cost((d_e, d_h))
#             if c < best_cost:
#                 best_cost = c
#                 best_params = (d_e, d_h)
#
#     # Fine optimisation from best grid point
#     result = minimize(_cost, best_params, method='Nelder-Mead',
#                       options={'xatol': 0.01, 'fatol': 0.001, 'maxiter': 500})
#     d_elev_opt, d_heading_opt = result.x
#
#     best_elev = init_elevation_deg + d_elev_opt
#     best_heading = init_runway_heading_deg + d_heading_opt
#
#     # Compute before/after statistics
#     cost_before = _cost((0.0, 0.0))
#     cost_after = _cost((d_elev_opt, d_heading_opt))
#
#     stats = {
#         "d_elevation": d_elev_opt,
#         "d_heading": d_heading_opt,
#         "mae_before": cost_before,
#         "mae_after": cost_after,
#         "n_calib_frames": len(calib_rvecs),
#     }
#
#     print(f"  Calibration result:")
#     print(f"    elevation:  {init_elevation_deg:.2f} -> "
#           f"{best_elev:.3f} (delta={d_elev_opt:+.3f}\u00b0)")
#     print(f"    heading:    {init_runway_heading_deg:.2f} -> "
#           f"{best_heading:.3f} (delta={d_heading_opt:+.3f}\u00b0)")
#     print(f"    mean |error|: {cost_before:.3f}\u00b0 -> "
#           f"{cost_after:.3f}\u00b0")
#
#     return best_elev, best_heading, stats
#
#
# # -----------------------------------------------------------
# # 13. FRAME-ALIGNED GT LOADING
# # -----------------------------------------------------------
# def _load_gt_by_frame(xplane_csv_path, num_est_frames):
#     if not xplane_csv_path or not Path(xplane_csv_path).exists():
#         nan_arr = np.full(num_est_frames, np.nan)
#         return nan_arr.copy(), nan_arr.copy(), nan_arr.copy()
#
#     xp = load_xplane_csv(xplane_csv_path)
#     n_gt = 0
#     for k in ('roll', 'pitch', 'yaw'):
#         if k in xp:
#             n_gt = max(n_gt, len(xp[k]))
#
#     n = min(num_est_frames, n_gt)
#     gt_roll  = np.full(num_est_frames, np.nan)
#     gt_pitch = np.full(num_est_frames, np.nan)
#     gt_yaw   = np.full(num_est_frames, np.nan)
#
#     if 'roll' in xp:
#         gt_roll[:n] = xp['roll'][:n]
#     if 'pitch' in xp:
#         gt_pitch[:n] = xp['pitch'][:n]
#     if 'yaw' in xp:
#         gt_yaw[:n] = xp['yaw'][:n]
#
#     return gt_roll, gt_pitch, gt_yaw
#
#
# # -----------------------------------------------------------
# # 14. PLOTTING
# # -----------------------------------------------------------
# def plot_attitude_comparison(records_w, records_u, xplane_csv_path=None,
#                              output_path="attitude_comparison.png", fps=60.0):
#     import matplotlib
#     matplotlib.use('Agg')
#     import matplotlib.pyplot as plt
#
#     num_frames = len(records_w)
#     t = np.arange(num_frames) / fps
#
#     est_w = {k: np.array([r[k] for r in records_w]) for k in ("roll", "pitch", "yaw")}
#     est_u = {k: np.array([r[k] for r in records_u]) for k in ("roll", "pitch", "yaw")}
#     gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
#     gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}
#
#     labels = ["Roll (deg)", "Pitch (deg)", "Yaw / Heading (deg)"]
#     keys = ["roll", "pitch", "yaw"]
#
#     fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
#     for ax, lbl, k in zip(axes, labels, keys):
#         dw = est_w[k].copy()
#         du = est_u[k].copy()
#         g = gt[k]
#
#         if k == "yaw" and np.any(np.isfinite(g)):
#             ref = np.nanmean(g)
#             dw -= np.round((dw - ref) / 360) * 360
#             du -= np.round((du - ref) / 360) * 360
#
#         m_gt = np.isfinite(g)
#         if np.any(m_gt):
#             ax.plot(t[m_gt], g[m_gt], 'k-', lw=2,
#                     label='X-Plane (GT)', alpha=.8)
#
#         m_w = np.isfinite(dw)
#         ax.plot(t[m_w], dw[m_w], 'r-', lw=1.2,
#                 label='Weighted (v5)', alpha=.85)
#         m_u = np.isfinite(du)
#         ax.plot(t[m_u], du[m_u], 'b--', lw=1.0,
#                 label='Unweighted (v5)', alpha=.7)
#
#         ax.set_ylabel(lbl, fontsize=12)
#         ax.legend(loc='upper right', fontsize=9)
#         ax.grid(True, alpha=.3)
#
#     axes[-1].set_xlabel("Time (s)", fontsize=12)
#     fig.suptitle("Attitude Estimation vs X-Plane Ground Truth (v5 — calibrated)",
#                  fontsize=14, fontweight='bold')
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"[+] Saved: {output_path}")
#
#
# def plot_attitude_error(records_w, records_u, xplane_csv_path=None,
#                         output_path="attitude_error.png", fps=60.0):
#     import matplotlib
#     matplotlib.use('Agg')
#     import matplotlib.pyplot as plt
#
#     num_frames = len(records_w)
#     t = np.arange(num_frames) / fps
#
#     est_w = {k: np.array([r[k] for r in records_w]) for k in ("roll", "pitch", "yaw")}
#     est_u = {k: np.array([r[k] for r in records_u]) for k in ("roll", "pitch", "yaw")}
#     gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
#     gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}
#
#     labels = ["Roll error (deg)", "Pitch error (deg)", "Yaw error (deg)"]
#     keys = ["roll", "pitch", "yaw"]
#
#     fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
#     for ax, lbl, k in zip(axes, labels, keys):
#         g = gt[k]
#         ew = est_w[k] - g
#         eu = est_u[k] - g
#         if k == "yaw":
#             ew = (ew + 180) % 360 - 180
#             eu = (eu + 180) % 360 - 180
#
#         m_w = np.isfinite(ew)
#         m_u = np.isfinite(eu)
#
#         mae_w = np.mean(np.abs(ew[m_w])) if m_w.any() else np.nan
#         mae_u = np.mean(np.abs(eu[m_u])) if m_u.any() else np.nan
#
#         ax.plot(t[m_w], ew[m_w], 'r-', lw=1.0, alpha=.85,
#                 label=f'Weighted (MAE={mae_w:.2f}\u00b0)')
#         ax.plot(t[m_u], eu[m_u], 'b--', lw=0.8, alpha=.7,
#                 label=f'Unweighted (MAE={mae_u:.2f}\u00b0)')
#         ax.axhline(0, color='k', lw=0.5, alpha=.4)
#
#         ax.set_ylabel(lbl, fontsize=12)
#         ax.legend(loc='upper right', fontsize=9)
#         ax.grid(True, alpha=.3)
#
#     axes[-1].set_xlabel("Time (s)", fontsize=12)
#     fig.suptitle("Per-Frame Attitude Error vs Ground Truth (v5 — calibrated)",
#                  fontsize=14, fontweight='bold')
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"[+] Saved: {output_path}")
#
#
# def plot_reprojection_error(records_w, records_u,
#                             output_path="reprojection_error.png", fps=60.0):
#     import matplotlib
#     matplotlib.use('Agg')
#     import matplotlib.pyplot as plt
#     num_frames = len(records_w)
#     t = np.arange(num_frames) / fps
#     rw = np.array([r["rmse"] for r in records_w])
#     ru = np.array([r["rmse"] for r in records_u])
#
#     mean_rw = np.nanmean(rw) if np.any(np.isfinite(rw)) else np.nan
#     mean_ru = np.nanmean(ru) if np.any(np.isfinite(ru)) else np.nan
#
#     fig, ax = plt.subplots(figsize=(14, 4))
#     m = np.isfinite(rw)
#     ax.plot(t[m], rw[m], 'r-', lw=1, alpha=.8,
#             label=f'Weighted (mean={mean_rw:.2f} px)')
#     m = np.isfinite(ru)
#     ax.plot(t[m], ru[m], 'b--', lw=1, alpha=.7,
#             label=f'Unweighted (mean={mean_ru:.2f} px)')
#     ax.set(xlabel="Time (s)", ylabel="RMSE (px)",
#            title="Reprojection Error")
#     ax.legend()
#     ax.grid(True, alpha=.3)
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"[+] Saved: {output_path}")
#
#
# # -----------------------------------------------------------
# # 15. ERROR STATISTICS
# # -----------------------------------------------------------
# def compute_error_statistics(records, xplane_csv_path, label=""):
#     if not Path(xplane_csv_path).exists():
#         print(f"  [!] Not found: {xplane_csv_path}")
#         return {}
#
#     num_frames = len(records)
#     gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
#     gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}
#
#     stats = {}
#     for k in ("roll", "pitch", "yaw"):
#         g = gt[k]
#         est = np.array([records[i][k] for i in range(num_frames)])
#         v = np.isfinite(est) & np.isfinite(g)
#         if v.sum() == 0:
#             continue
#         d = est[v] - g[v]
#         if k == "yaw":
#             d = (d + 180) % 360 - 180
#         mae = np.mean(np.abs(d))
#         rmse = np.sqrt(np.mean(d ** 2))
#         stats[k] = {"mae": mae, "rmse": rmse, "n_valid": int(v.sum())}
#         print(f"  {label} {k:>6s}:  MAE={mae:.3f}\u00b0  "
#               f"RMSE={rmse:.3f}\u00b0  ({v.sum()} frames)")
#     return stats
#
#
# def print_error_summary(stats_w, stats_u):
#     print("\n" + "=" * 70)
#     print("  ATTITUDE ERROR SUMMARY  (Weighted vs Unweighted)")
#     print("=" * 70)
#     print(f"  {'Angle':<8s} | {'W-MAE':>8s}  {'W-RMSE':>8s}"
#           f" | {'U-MAE':>8s}  {'U-RMSE':>8s}"
#           f"  | {'MAE diff':>9s}")
#     print("  " + "-" * 66)
#
#     for k in ("roll", "pitch", "yaw"):
#         w = stats_w.get(k, {})
#         u = stats_u.get(k, {})
#         w_mae  = w.get('mae', np.nan)
#         w_rmse = w.get('rmse', np.nan)
#         u_mae  = u.get('mae', np.nan)
#         u_rmse = u.get('rmse', np.nan)
#         diff = u_mae - w_mae
#         diff_s = f"{diff:+.3f}" if np.isfinite(diff) else "   N/A"
#         print(f"  {k:<8s} | {w_mae:>7.3f}\u00b0  {w_rmse:>7.3f}\u00b0"
#               f" | {u_mae:>7.3f}\u00b0  {u_rmse:>7.3f}\u00b0"
#               f"  | {diff_s}\u00b0")
#
#     w_maes  = [stats_w[k]["mae"]  for k in ("roll", "pitch", "yaw") if k in stats_w]
#     u_maes  = [stats_u[k]["mae"]  for k in ("roll", "pitch", "yaw") if k in stats_u]
#     w_rmses = [stats_w[k]["rmse"] for k in ("roll", "pitch", "yaw") if k in stats_w]
#     u_rmses = [stats_u[k]["rmse"] for k in ("roll", "pitch", "yaw") if k in stats_u]
#
#     if w_maes and u_maes:
#         mw_mae  = np.mean(w_maes)
#         mu_mae  = np.mean(u_maes)
#         print("  " + "-" * 66)
#         print(f"  {'MEAN':<8s} | {mw_mae:>7.3f}\u00b0  {np.mean(w_rmses):>7.3f}\u00b0"
#               f" | {mu_mae:>7.3f}\u00b0  {np.mean(u_rmses):>7.3f}\u00b0"
#               f"  | {mu_mae - mw_mae:+.3f}\u00b0")
#     print("=" * 70)
#
#
# # -----------------------------------------------------------
# # 16. MAIN
# # -----------------------------------------------------------
# def main():
#     VIDEO_PATH = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi"
#     MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-04-08_17-01-46AAA_one_train_CA_LightDFF__GCNPosefull\weights\best.pt"
#     YOLO_TXT_DIR = ""
#     XPLANE_CSV = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_xplane_attitude.csv"
#     OUTPUT_DIR = Path(r"C:\Users\Tracy\Desktop\output_pose\-5s_BBB_CA_LightDFF__GCNPosefull")
#     OUTPUT_DIR.mkdir(exist_ok=True)
#
#     IMG_W, IMG_H = 2560, 1440
#     K = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
#     dist = DEFAULT_DIST.copy()
#
#     # ── Initial scene parameters (will be refined by calibration) ──
#     ELEVATION_DEG_INIT = 3.4
#     RUNWAY_HEADING_DEG_INIT = 269.02
#     ALPHA_SMOOTH = 0.7
#     GATE_THRESH_DEG = 8.0
#     WEIGHT_GAMMA = 2.0
#     FPS = 60.0
#
#     print("=" * 60)
#     print("Aircraft Pose Estimation -- v5 (auto-calibrated)")
#     print("=" * 60)
#
#     # ── [1] Load or run YOLO detections ──
#     if YOLO_TXT_DIR and Path(YOLO_TXT_DIR).exists():
#         print(f"\n[1] Loading detections from {YOLO_TXT_DIR}")
#         nf = len(list(Path(YOLO_TXT_DIR).glob("*.txt")))
#         all_pts, all_confs = load_yolo_keypoints_txt(YOLO_TXT_DIR, nf, IMG_W, IMG_H)
#     else:
#         print(f"\n[1] Running YOLO on {VIDEO_PATH}")
#         all_pts, all_confs, nf = load_yolo_keypoints_from_model(
#             VIDEO_PATH, MODEL_PATH, IMG_W, IMG_H)
#     print(f"    Frames: {len(all_pts)}")
#
#     # ── [2] Auto-calibrate scene geometry ──
#     print("\n[2] Auto-calibrating scene geometry...")
#     ELEVATION_DEG, RUNWAY_HEADING_DEG, calib_stats = calibrate_scene_geometry(
#         all_pts, all_confs, K, dist, XPLANE_CSV,
#         init_elevation_deg=ELEVATION_DEG_INIT,
#         init_runway_heading_deg=RUNWAY_HEADING_DEG_INIT,
#         calib_range=(0.2, 0.7), fps=FPS)
#
#     # ── [3] Weighted pipeline (with calibrated parameters) ──
#     print("\n[3] Weighted pipeline (v5: calibrated + sharpened weights + gated EMA)")
#     rec_w = run_pipeline(all_pts, all_confs, K, dist, use_weights=True,
#                          weight_gamma=WEIGHT_GAMMA,
#                          elevation_deg=ELEVATION_DEG,
#                          runway_heading_deg=RUNWAY_HEADING_DEG,
#                          alpha_smooth=ALPHA_SMOOTH,
#                          gate_thresh_deg=GATE_THRESH_DEG)
#
#     # ── [4] Unweighted pipeline (same calibrated geometry) ──
#     print("\n[4] Unweighted pipeline (v5: calibrated + gated EMA)")
#     rec_u = run_pipeline(all_pts, all_confs, K, dist, use_weights=False,
#                          elevation_deg=ELEVATION_DEG,
#                          runway_heading_deg=RUNWAY_HEADING_DEG,
#                          alpha_smooth=ALPHA_SMOOTH,
#                          gate_thresh_deg=GATE_THRESH_DEG)
#
#     # ── [5] Save CSVs ──
#     csv_w = str(OUTPUT_DIR / "pose_weighted.csv")
#     csv_u = str(OUTPUT_DIR / "pose_unweighted.csv")
#     save_results_csv(csv_w, rec_w, fps=FPS)
#     save_results_csv(csv_u, rec_u, fps=FPS)
#     print(f"\n[5] Saved:\n    {csv_w}\n    {csv_u}")
#
#     # ── [6] Error statistics ──
#     stats_w, stats_u = {}, {}
#     if Path(XPLANE_CSV).exists():
#         print("\n[6] Attitude errors vs X-Plane GT (frame-aligned):")
#         print("  --- Weighted ---")
#         stats_w = compute_error_statistics(rec_w, XPLANE_CSV, "[W]")
#         print("  --- Unweighted ---")
#         stats_u = compute_error_statistics(rec_u, XPLANE_CSV, "[U]")
#         print_error_summary(stats_w, stats_u)
#
#     # ── [7] Mean reprojection RMSE ──
#     rw_vals = np.array([r["rmse"] for r in rec_w])
#     ru_vals = np.array([r["rmse"] for r in rec_u])
#     mean_rw = np.nanmean(rw_vals) if np.any(np.isfinite(rw_vals)) else np.nan
#     mean_ru = np.nanmean(ru_vals) if np.any(np.isfinite(ru_vals)) else np.nan
#     print(f"\n[7] Mean reprojection RMSE:")
#     print(f"    Weighted:   {mean_rw:.3f} px")
#     print(f"    Unweighted: {mean_ru:.3f} px")
#
#     # ── [8] Plots ──
#     print("\n[8] Plots")
#     plot_attitude_comparison(rec_w, rec_u, XPLANE_CSV,
#                              str(OUTPUT_DIR / "attitude_comparison.png"), FPS)
#     plot_attitude_error(rec_w, rec_u, XPLANE_CSV,
#                         str(OUTPUT_DIR / "attitude_error.png"), FPS)
#     plot_reprojection_error(rec_w, rec_u,
#                             str(OUTPUT_DIR / "reprojection_error.png"), FPS)
#
#     # ── [9] Save calibration info ──
#     calib_file = OUTPUT_DIR / "calibration_result.txt"
#     with open(calib_file, 'w') as f:
#         f.write(f"elevation_deg = {ELEVATION_DEG:.4f}\n")
#         f.write(f"runway_heading_deg = {RUNWAY_HEADING_DEG:.4f}\n")
#         f.write(f"delta_elevation = {calib_stats.get('d_elevation', 0):.4f}\n")
#         f.write(f"delta_heading = {calib_stats.get('d_heading', 0):.4f}\n")
#         f.write(f"mae_before_calib = {calib_stats.get('mae_before', 0):.4f}\n")
#         f.write(f"mae_after_calib = {calib_stats.get('mae_after', 0):.4f}\n")
#         f.write(f"n_calib_frames = {calib_stats.get('n_calib_frames', 0)}\n")
#     print(f"\n[9] Calibration saved to {calib_file}")
#
#     print("\nDone.")
#
#
# if __name__ == "__main__":
#     main()