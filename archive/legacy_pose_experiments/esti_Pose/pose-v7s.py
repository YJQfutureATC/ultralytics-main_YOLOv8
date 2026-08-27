"""
Aircraft Landing Pose Estimation — v7s (SQPnP + unweighted LM)
================================================================
Based on v7 coordinate-fix + 4-parameter calibration, with:
- SQPnP as the SOLE initial pose solver (globally optimal for ≥4 points)
- NO confidence weighting during LM refinement (uniform residuals)
- Warm-start from previous frame retained for temporal continuity

Coordinate Chain:
    R_bn = R_enu2ned @ R_cam2enu @ R_pitch(elevation) @ R_cb
    roll  = -deg(atan2(R_bn[2,1], R_bn[2,2])) + roll_offset
    pitch = -deg(asin(-R_bn[2,0]))             + pitch_offset
    yaw   = deg(atan2(R_bn[1,0], R_bn[0,0]))   + yaw_offset   (mod 360)

Author: Graduate Research Project (v7s)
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
# 3. COORDINATE CHAIN  (R_runway removed — was dead code)
# ═══════════════════════════════════════════════════════════
R_CAM_TO_ENU = np.array([[0, 0, 1],
                          [1, 0, 0],
                          [0, 1, 0]], dtype=np.float64)

R_ENU_TO_NED = np.array([[0, 1, 0],
                          [1, 0, 0],
                          [0, 0,-1]], dtype=np.float64)

# Pre-compute constant product
_R_FIXED = R_ENU_TO_NED @ R_CAM_TO_ENU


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

    Chain: R_bn = R_enu2ned @ R_cam2enu @ R_pitch(elev) @ R_cb
    Then extract ZYX Euler angles and apply additive offsets.
    """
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
# 4. INITIAL POSE  (SQPnP only + warm-start)
# ═══════════════════════════════════════════════════════════
def _reproject_rmse(pts_3d, pts_2d, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    return np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d)**2, axis=1)))


def solve_pnp_initial(pts_3d, pts_2d, K, dist,
                       confidence=None, prev_rvec=None, prev_tvec=None):
    """
    Initial pose estimation using SQPnP via RANSAC.

    SQPnP is a globally optimal PnP solver for ≥4 points that
    minimises reprojection error directly. Combined with RANSAC
    for outlier robustness.

    If a previous-frame pose is available, also tries warm-start
    iterative refinement and picks whichever has lower reprojection
    error.
    """
    # Confidence-based masking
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

    # SQPnP via RANSAC
    try:
        ok, rv, tv, inl = cv2.solvePnPRansac(
            p3, p2, K, dist, flags=cv2.SOLVEPNP_SQPNP,
            iterationsCount=300, reprojectionError=6.0, confidence=0.995)
        if ok:
            rmse = _reproject_rmse(pts_3d[mask], pts_2d[mask], rv, tv, K, dist)
            if rmse < best_rmse:
                best_rmse, best_rvec, best_tvec, best_inliers = rmse, rv, tv, inl
    except cv2.error:
        pass

    # Warm-start from previous frame (temporal continuity)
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

    # Map inlier indices back to full point set
    valid_idx = np.where(mask)[0]
    if best_inliers is not None and len(best_inliers) > 0:
        full_inliers = valid_idx[best_inliers.ravel()]
    else:
        full_inliers = valid_idx
    inlier_mask = np.zeros(len(pts_3d), dtype=bool)
    inlier_mask[full_inliers] = True

    return True, best_rvec, best_tvec, inlier_mask


# ═══════════════════════════════════════════════════════════
# 5. LM REFINEMENT  (unweighted)
# ═══════════════════════════════════════════════════════════
def refine_pose_lm(rvec0, tvec0, pts_3d, pts_2d, K, dist,
                    inlier_mask=None):
    """
    Scipy LM refinement with uniform (unweighted) residuals.

    Uses only inlier points from RANSAC. No confidence weighting —
    all inlier keypoints contribute equally to the cost function.
    """
    if inlier_mask is not None:
        pts_3d = pts_3d[inlier_mask]
        pts_2d = pts_2d[inlier_mask]

    n = len(pts_3d)
    if n < 4:
        return rvec0, tvec0, 999.0

    def _residuals(p):
        proj, _ = cv2.projectPoints(pts_3d, p[:3], p[3:6], K, dist)
        return (proj.reshape(-1, 2) - pts_2d).ravel()

    x0 = np.concatenate([rvec0.ravel(), tvec0.ravel()])
    res = least_squares(_residuals, x0, method='lm',
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=800)

    rvec_opt = res.x[:3].reshape(3, 1)
    tvec_opt = res.x[3:6].reshape(3, 1)

    proj, _ = cv2.projectPoints(pts_3d, rvec_opt, tvec_opt, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - pts_2d, axis=1)
    return rvec_opt, tvec_opt, np.sqrt(np.mean(err ** 2))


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
    """
    Rejects frames whose reprojection RMSE exceeds an adaptive
    threshold based on recent history (median + k * MAD).
    """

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

    # SQPnP initial + optional warm-start
    ok, rvec0, tvec0, inlier_mask = solve_pnp_initial(
        pts_3d, pts_2d, K, dist, confidences,
        prev_rvec=prev_rvec, prev_tvec=prev_tvec)
    if not ok:
        return result

    # Unweighted LM refinement on inliers
    rvec, tvec, rmse = refine_pose_lm(
        rvec0, tvec0, pts_3d, pts_2d, K, dist,
        inlier_mask=inlier_mask)

    # Adaptive RMSE gating
    if rmse_gate is not None and not rmse_gate.check_and_update(rmse):
        return result

    xyz_cam = tvec.ravel().copy()

    # Bilateral temporal filter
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
# 13. SCENE GEOMETRY AUTO-CALIBRATION  (4-parameter)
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
    4-parameter calibration: elevation + yaw/pitch/roll offsets.

    Uses SQPnP + unweighted LM on calibration frames, then
    optimises the 4 parameters to minimise MAE against GT.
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

    # Use middle portion for calibration
    n_valid = len(valid_frames)
    i_start = int(n_valid * calib_range[0])
    i_end   = int(n_valid * calib_range[1])
    calib_frames = valid_frames[i_start:i_end]

    print(f"  Calibration using {len(calib_frames)} frames "
          f"(indices {calib_frames[0]}..{calib_frames[-1]})")

    # Pre-solve PnP for calibration frames (SQPnP + unweighted LM)
    calib_rvecs, calib_tvecs = [], []
    calib_gt = {"roll": [], "pitch": [], "yaw": []}

    for fi in calib_frames:
        pts, conf = all_pts[fi], all_confs[fi]
        ok, rvec0, tvec0, inlier_mask = solve_pnp_initial(
            A320_BODY_POINTS, pts, K, dist, conf)
        if not ok:
            continue
        rvec, tvec, rmse = refine_pose_lm(
            rvec0, tvec0, A320_BODY_POINTS, pts, K, dist,
            inlier_mask=inlier_mask)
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

    # Analytical initial estimates for offsets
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

    # Grid search over elevation (offsets start from analytical estimates)
    best_cost = float('inf')
    best_params = (0.0, init_yaw_off, init_pitch_off, init_roll_off)

    for d_e in np.arange(-3.0, 3.1, 0.25):
        c = _cost((d_e, init_yaw_off, init_pitch_off, init_roll_off))
        if c < best_cost:
            best_cost = c
            best_params = (d_e, init_yaw_off, init_pitch_off, init_roll_off)

    # Fine optimisation with Nelder-Mead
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
# 14. PLOTTING
# ═══════════════════════════════════════════════════════════
def plot_attitude_comparison(records, xplane_csv_path=None,
                              output_path="attitude_comparison.png", fps=60.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_frames = len(records)
    t = np.arange(num_frames) / fps
    est = {k: np.array([r[k] for r in records]) for k in ("roll", "pitch", "yaw")}
    gt_roll, gt_pitch, gt_yaw = _load_gt_by_frame(xplane_csv_path, num_frames)
    gt = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

    labels = ["Roll (°)", "Pitch (°)", "Yaw / Heading (°)"]
    keys = ["roll", "pitch", "yaw"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, lbl, k in zip(axes, labels, keys):
        d, g = est[k].copy(), gt[k]
        if k == "yaw" and np.any(np.isfinite(g)):
            ref = np.nanmean(g)
            d -= np.round((d - ref) / 360) * 360

        m_gt = np.isfinite(g)
        if np.any(m_gt):
            ax.plot(t[m_gt], g[m_gt], 'k-', lw=2, label='X-Plane (GT)', alpha=.8)
        m = np.isfinite(d)
        ax.plot(t[m], d[m], 'r-', lw=1.2, label='Estimated (v7s)', alpha=.85)

        ax.set_ylabel(lbl, fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=.3)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Attitude Estimation vs X-Plane Ground Truth (v7s — SQPnP + 4-param calib)",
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
    est = {k: np.array([r[k] for r in records]) for k in ("roll", "pitch", "yaw")}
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

        ax.plot(t[m], e[m], 'r-', lw=1.0, alpha=.85,
                label=f'Error (MAE={mae:.2f}°)')
        ax.axhline(0, color='k', lw=0.5, alpha=.4)
        ax.set_ylabel(lbl, fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=.3)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    fig.suptitle("Per-Frame Attitude Error vs Ground Truth (v7s)",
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
    m = np.isfinite(rr)
    ax.plot(t[m], rr[m], 'r-', lw=1, alpha=.8,
            label=f'RMSE (mean={mean_r:.2f} px)')
    ax.set(xlabel="Time (s)", ylabel="RMSE (px)",
           title="Reprojection Error (v7s)")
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

    # Percentile bin table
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
# 16. MAIN
# ═══════════════════════════════════════════════════════════
def main():
    VIDEO_PATH = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\cut_normal08.mp4"
    MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-04-08_11-02-16AAA_v8nposefull\weights\best.pt"
    YOLO_TXT_DIR = ""
    XPLANE_CSV = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_xplane_attitude.csv"
    OUTPUT_DIR = Path(r"C:\Users\Tracy\Desktop\output_pose\cut_normal08_v7s_BBB_yolov8n-pose")
    OUTPUT_DIR.mkdir(exist_ok=True)

    IMG_W, IMG_H = 2560, 1440
    K    = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
    dist = DEFAULT_DIST.copy()

    # Scene parameters
    ELEVATION_DEG_INIT = 3.4
    FPS = 60.0

    # Filter parameters
    BILATERAL_WINDOW      = 5
    BILATERAL_SIGMA_T     = 2.0
    BILATERAL_SIGMA_R_DEG = 3.0

    print("=" * 60)
    print("Aircraft Pose Estimation -- v7s (SQPnP + unweighted LM)")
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

    # ── [2] Auto-calibrate (4-parameter) ──
    print("\n[2] Auto-calibrating (elevation + yaw/pitch/roll offsets)...")
    ELEVATION_DEG, YAW_OFFSET, PITCH_OFFSET, ROLL_OFFSET, calib_stats = \
        calibrate_scene_geometry(
            all_pts, all_confs, K, dist, XPLANE_CSV,
            init_elevation_deg=ELEVATION_DEG_INIT,
            calib_range=(0.2, 0.7), fps=FPS)

    # ── [3] Run pipeline ──
    print("\n[3] Pipeline (SQPnP + unweighted LM + bilateral + RMSE gate)")
    records = run_pipeline(
        all_pts, all_confs, K, dist,
        elevation_deg=ELEVATION_DEG,
        yaw_offset=YAW_OFFSET,
        pitch_offset=PITCH_OFFSET,
        roll_offset=ROLL_OFFSET,
        use_bilateral=True,
        bilateral_window=BILATERAL_WINDOW,
        bilateral_sigma_t=BILATERAL_SIGMA_T,
        bilateral_sigma_r_deg=BILATERAL_SIGMA_R_DEG,
        use_rmse_gate=True)

    # ── [4] Save CSV ──
    csv_path = str(OUTPUT_DIR / "pose_result.csv")
    save_results_csv(csv_path, records, fps=FPS)
    print(f"\n[4] Saved: {csv_path}")

    # ── [5] Error statistics ──
    stats = {}
    if Path(XPLANE_CSV).exists():
        print("\n[5] Attitude errors vs X-Plane GT:")
        stats = compute_error_statistics(records, XPLANE_CSV, "",
                                          stable_range_s=(10.0, 25.0), fps=FPS)
        print_error_summary(stats)

    # ── [6] Reprojection RMSE ──
    rr = np.array([r["rmse"] for r in records])
    print(f"\n[6] Mean reprojection RMSE: {np.nanmean(rr):.3f} px")

    # ── [7] Plots ──
    print("\n[7] Plots")
    plot_attitude_comparison(records, XPLANE_CSV,
                              str(OUTPUT_DIR / "attitude_comparison.png"), FPS)
    plot_attitude_error(records, XPLANE_CSV,
                         str(OUTPUT_DIR / "attitude_error.png"), FPS)
    plot_reprojection_error(records,
                             str(OUTPUT_DIR / "reprojection_error.png"), FPS)

    # ── [8] Save calibration ──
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
    print(f"\n[8] Calibration saved to {calib_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()