# """
# Synthetic Validation Script (v4-fixed)
# ========================================
# Validates the v4-fixed pipeline (proven working coordinate chain,
# XYZ extracted before EMA smoothing).
#
# Generates synthetic 2D keypoints from known Euler angles using the
# same forward model as the pipeline, then runs estimation and
# compares against ground truth.
#
# Usage:  python demo_synthetic_v4.py
# """
#
# import sys
# from pathlib import Path
#
# import cv2
# import numpy as np
#
# # ── Ensure the weighted module is importable from the same directory ──
# sys.path.insert(0, str(Path(__file__).parent))
#
# from pose_estimation_weighted_v4 import (
#     A320_BODY_POINTS, NUM_KP,
#     build_camera_matrix, DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY,
#     DEFAULT_DIST,
#     R_CAM_TO_ENU, R_ENU_TO_NED,
#     _build_R_pitch, _build_R_runway,
#     run_pipeline, save_results_csv,
#     plot_attitude_comparison, plot_reprojection_error,
#     compute_error_statistics,
# )
#
# # -----------------------------------------------------------
# # CONFIGURATION  (define all constants used in main)
# # -----------------------------------------------------------
# NF = 300                 # number of synthetic frames
# FPS = 30.0               # frames per second
# RUNWAY_HDG = 269.2       # runway heading (degrees, true north)
# ELEV = 3.0               # camera elevation angle (degrees)
#
#
# def generate_synthetic_landing(
#     num_frames=300, fps=30.0,
#     runway_heading_deg=269.2, elevation_deg=3.0,
#     seed=42,
# ):
#     """
#     Generate synthetic 2D keypoint detections from known Euler angles.
#
#     Forward model (must be the EXACT INVERSE of the estimation chain):
#
#       Estimation chain:
#         R_bn = R_runway @ R_enu_to_ned @ R_cam_to_enu @ R_pitch @ R_cb
#         then extract roll, pitch, yaw from R_bn with sign corrections.
#
#       Forward model (for generating test data):
#         Given ground-truth roll, pitch, yaw -> build R_bn
#         R_cb = R_pitch^T @ R_cam_to_enu^T @ R_enu_to_ned^T @ R_runway^T @ R_bn
#         Project body points through R_cb + tvec + K
#     """
#     rng = np.random.default_rng(seed)
#     K = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
#     dist = DEFAULT_DIST
#
#     # Build the fixed parts of the chain
#     R_pitch = _build_R_pitch(elevation_deg)
#     R_runway = _build_R_runway(runway_heading_deg)
#
#     # The "camera-to-body-NED" part (everything except R_cb):
#     # R_bn = R_runway @ R_enu_to_ned @ R_cam_to_enu @ R_pitch @ R_cb
#     # So: R_cb = (R_runway @ R_enu_to_ned @ R_cam_to_enu @ R_pitch)^T @ R_bn
#     R_chain = R_runway @ R_ENU_TO_NED @ R_CAM_TO_ENU @ R_pitch
#     R_chain_inv = R_chain.T  # inverse = transpose for rotation matrices
#
#     pts_2d_list, conf_list = [], []
#     gt_roll, gt_pitch, gt_yaw = [], [], []
#
#     for i in range(num_frames):
#         t = i / fps
#         progress = t / (num_frames / fps)
#
#         # Ground-truth Euler angles (X-Plane convention)
#         roll  = 1.5 * np.sin(2 * np.pi * 0.15 * t) * (1 - 0.5 * progress)
#         pitch = 3.0 - 2.0 * progress + 0.3 * np.sin(2 * np.pi * 0.1 * t)
#         yaw   = 272.0 + 0.5 * np.sin(2 * np.pi * 0.05 * t)
#
#         gt_roll.append(roll)
#         gt_pitch.append(pitch)
#         gt_yaw.append(yaw)
#
#         # Build R_bn from Euler angles
#         # The estimation code extracts:
#         #   yaw_raw   = atan2(R_bn[1,0], R_bn[0,0])
#         #   pitch_raw = asin(-R_bn[2,0])
#         #   roll_raw  = atan2(R_bn[2,1], R_bn[2,2])
#         #   roll_out  = -roll_raw
#         #   pitch_out = -pitch_raw
#         #   yaw_out   = (runway_heading + yaw_raw) % 360
#         #
#         # Inverting:
#         #   roll_raw  = -roll_out
#         #   pitch_raw = -pitch_out
#         #   yaw_raw   = yaw_out - runway_heading
#         roll_raw  = np.radians(-roll)
#         pitch_raw = np.radians(-pitch)
#         yaw_raw   = np.radians(yaw - runway_heading_deg)
#
#         # Build R_bn from ZYX angles (yaw_raw, pitch_raw, roll_raw)
#         cy, sy = np.cos(yaw_raw), np.sin(yaw_raw)
#         cp, sp = np.cos(pitch_raw), np.sin(pitch_raw)
#         cr, sr = np.cos(roll_raw), np.sin(roll_raw)
#
#         R_bn = np.array([
#             [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
#             [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
#             [  -sp,           cp*sr,           cp*cr     ],
#         ])
#
#         # Recover R_cb from R_bn
#         R_cb = R_chain_inv @ R_bn
#
#         # Aircraft position: approach from the runway direction
#         heading_rad = np.radians(272.0)
#         dist_app = 2000 - 1200 * progress
#         # Position in camera frame (approximate)
#         pos_cam = np.array([
#             50 * np.sin(heading_rad - np.radians(runway_heading_deg)),
#             -(80 - 75 * progress) * np.sin(np.radians(elevation_deg)),
#             dist_app * 0.25,
#         ])
#         tvec_cam = pos_cam.reshape(3, 1)
#
#         # Project body points to image
#         rvec_cam, _ = cv2.Rodrigues(R_cb)
#         pts_proj, _ = cv2.projectPoints(
#             A320_BODY_POINTS, rvec_cam, tvec_cam, K, dist)
#         pts_2d = pts_proj.reshape(-1, 2)
#
#         # Check if points are within image bounds
#         in_bounds = np.all((pts_2d[:, 0] > 0) & (pts_2d[:, 0] < 2560) &
#                            (pts_2d[:, 1] > 0) & (pts_2d[:, 1] < 1440))
#
#         if not in_bounds or progress < 0.05:
#             pts_2d_list.append(np.full((NUM_KP, 2), np.nan))
#             conf_list.append(np.zeros(NUM_KP))
#             continue
#
#         # Add detection noise
#         noise_scale = 1.5 + 1.5 * (1 - progress)
#         pts_2d_noisy = pts_2d + rng.normal(0, noise_scale, pts_2d.shape)
#
#         # Confidence scores
#         base_conf = 0.7 + 0.25 * progress
#         conf = np.clip(base_conf + rng.normal(0, 0.08, NUM_KP), 0.1, 0.99)
#
#         # Occasional occlusion
#         if rng.random() < 0.15:
#             bad = rng.integers(0, NUM_KP)
#             conf[bad] = rng.uniform(0.05, 0.25)
#             pts_2d_noisy[bad] += rng.normal(0, 8, 2)
#
#         pts_2d_list.append(pts_2d_noisy)
#         conf_list.append(conf)
#
#     return dict(
#         pts_2d_list=pts_2d_list, conf_list=conf_list,
#         gt_roll=np.array(gt_roll), gt_pitch=np.array(gt_pitch),
#         gt_yaw=np.array(gt_yaw))
#
#
# def main():
#     OUT = Path(r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\esti_Pose\ligthtdff_coordatt")
#     OUT.mkdir(parents=True, exist_ok=True)
#
#     K = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
#     dist = DEFAULT_DIST
#
#     print("=" * 60)
#     print("Synthetic Validation (v4-fixed — proven chain)")
#     print("=" * 60)
#
#     print(f"\n[1] Generating {NF} frames  "
#           f"(runway heading={RUNWAY_HDG} deg, aircraft ~272 deg)")
#     synth = generate_synthetic_landing(NF, FPS, RUNWAY_HDG, ELEV)
#
#     # Save ground truth CSV
#     import pandas as pd
#     gt_csv = str(OUT / "xplane_simulated_gt.csv")
#     pd.DataFrame(dict(
#         frame=np.arange(NF), time=np.arange(NF) / FPS,
#         roll=synth["gt_roll"], pitch=synth["gt_pitch"],
#         yaw=synth["gt_yaw"],
#     )).to_csv(gt_csv, index=False)
#     print(f"    GT saved to {gt_csv}")
#
#     print("\n[2] Weighted pipeline")
#     rw = run_pipeline(synth["pts_2d_list"], synth["conf_list"], K, dist,
#                       use_weights=True, elevation_deg=ELEV,
#                       runway_heading_deg=RUNWAY_HDG,
#                       alpha_smooth=0.0)  # no EMA for synthetic (clean test)
#
#     print("\n[3] Unweighted pipeline")
#     ru = run_pipeline(synth["pts_2d_list"], synth["conf_list"], K, dist,
#                       use_weights=False, elevation_deg=ELEV,
#                       runway_heading_deg=RUNWAY_HDG,
#                       alpha_smooth=0.0)
#
#     # Save results
#     save_results_csv(str(OUT / "pose_weighted_synthetic.csv"), rw, fps=FPS)
#     save_results_csv(str(OUT / "pose_unweighted_synthetic.csv"), ru, fps=FPS)
#
#     print("\n[4] Errors vs ground truth:")
#     print("  --- Weighted ---")
#     compute_error_statistics(rw, gt_csv, "[W]")
#     print("  --- Unweighted ---")
#     compute_error_statistics(ru, gt_csv, "[U]")
#
#     print("\n[5] Plots")
#     plot_attitude_comparison(rw, ru, gt_csv,
#                              str(OUT / "attitude_comparison_synthetic.png"), FPS)
#     plot_reprojection_error(rw, ru,
#                             str(OUT / "reprojection_error_synthetic.png"), FPS)
#     print(f"\nDone. Check {OUT} for outputs.")
#
#
# if __name__ == "__main__":
#     main()