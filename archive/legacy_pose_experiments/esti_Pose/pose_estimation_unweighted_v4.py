# """
# Aircraft Landing Pose Estimation — Unweighted Version (v4)
# ===========================================================
# Identical coordinate chain to weighted v4, but with:
#   - No confidence gating in RANSAC
#   - Uniform weighting in LM refinement (uses cv2.SOLVEPNP_ITERATIVE)
#
# This script imports everything from pose_estimation_weighted_v4.py and
# runs the pipeline with use_weights=False.
#
# See pose_estimation_weighted_v4.py for coordinate chain docs.
# """
#
# from pose_estimation_weighted_v4 import (
#     Path,
#     build_camera_matrix, DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY,
#     DEFAULT_DIST,
#     load_yolo_keypoints_txt, load_yolo_keypoints_from_model,
#     run_pipeline, save_results_csv,
#     compute_error_statistics,
# )
#
#
# def main():
#     VIDEO_PATH = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi"
#     MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-03-31_09-43-45_CA_LightDFF_fused\weights\best.pt"
#     YOLO_TXT_DIR = ""
#     XPLANE_CSV = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_xplane_attitude.csv"
#     OUTPUT_DIR = Path(r"C:\Users\Tracy\Desktop\output_pose\unweight_v4_lightdff")
#     OUTPUT_DIR.mkdir(exist_ok=True)
#
#     IMG_W, IMG_H = 2560, 1440
#     K = build_camera_matrix(DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY)
#     dist = DEFAULT_DIST.copy()
#
#     ELEVATION_DEG = 3.0
#     RUNWAY_HEADING_DEG = 270.0 - 0.8
#     ALPHA_SMOOTH = 0.7
#     FPS = 60.0
#
#     print("=" * 60)
#     print("Aircraft Pose Estimation -- UNWEIGHTED (v4)")
#     print("=" * 60)
#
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
#     print("\n[2] Running unweighted pipeline")
#     records = run_pipeline(all_pts, all_confs, K, dist, use_weights=False,
#                            elevation_deg=ELEVATION_DEG,
#                            runway_heading_deg=RUNWAY_HEADING_DEG,
#                            alpha_smooth=ALPHA_SMOOTH)
#
#     csv_out = str(OUTPUT_DIR / "pose_unweighted.csv")
#     save_results_csv(csv_out, records, fps=FPS)
#     print(f"\n[3] Saved to {csv_out}")
#
#     if Path(XPLANE_CSV).exists():
#         print("\n[4] Errors vs X-Plane:")
#         compute_error_statistics(records, XPLANE_CSV, "[U]")
#
#     print("\nDone.")
#
#
# if __name__ == "__main__":
#     main()