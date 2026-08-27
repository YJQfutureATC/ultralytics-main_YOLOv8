# import cv2
# import numpy as np
# from ultralytics import YOLO
#
#
# # =========================
# # 1. 基本配置
# # =========================
#
# MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main\Tracy\2025-11-19_21-30-03yolo11--pose\weights\best.pt"           # 你的 YOLO11-Pose 模型
# VIDEO_INPUT = r"F:\copy_lenovo\XplaneDatasets\0720\normal\normal01.mp4"       # 输入视频
# VIDEO_OUTPUT = "output_pose.mp4"  # 输出视频
#
# KEYPOINT_NAMES = [
#     "head",
#     "left_wing",
#     "right_wing",
#     "left_engine",
#     "right_engine",
#     "left_gear",
#     "right_gear",
#     "central_gear"
# ]
#
# NUM_KEYPOINTS = len(KEYPOINT_NAMES)
#
# # 每个关键点的显示颜色（BGR）
# KEYPOINT_COLORS = [
#     (0, 0, 255),      # head - red
#     (255, 0, 0),      # left_wing - blue
#     (0, 255, 0),      # right_wing - green
#     (0, 165, 255),    # left_engine - orange
#     (128, 0, 128),    # right_engine - purple
#     (42, 42, 165),    # left_gear - brown
#     (203, 192, 255),  # right_gear - pink
#     (128, 128, 128)   # central_gear - gray
# ]
#
#
# # =========================
# # 2. 主函数
# # =========================
#
# def main():
#
#     # ---------- 加载模型 ----------
#     model = YOLO(MODEL_PATH)
#
#     # ---------- 打开视频 ----------
#     cap = cv2.VideoCapture(VIDEO_INPUT)
#     if not cap.isOpened():
#         raise RuntimeError("Cannot open input video")
#
#     # ---------- 获取视频参数 ----------
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))     # 1920
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))   # 1080
#     fps = cap.get(cv2.CAP_PROP_FPS)                     # 36.15
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#
#     print(f"Video info: {width}x{height}, FPS={fps:.2f}, Frames={total_frames}")
#
#     # ---------- 视频写入器 ----------
#     fourcc = cv2.VideoWriter_fourcc(*"mp4v")
#     writer = cv2.VideoWriter(
#         VIDEO_OUTPUT,
#         fourcc,
#         fps,
#         (width, height)
#     )
#
#     frame_idx = 0
#
#     # =========================
#     # 3. 逐帧推理
#     # =========================
#
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         frame_idx += 1
#         print(f"Processing frame {frame_idx}/{total_frames}", end="\r")
#
#         # ---------- YOLO-Pose 推理 ----------
#         results = model(frame, verbose=False)
#
#         result = results[0]
#
#         # 若没有检测到关键点，直接写原帧
#         if result.keypoints is None:
#             writer.write(frame)
#             continue
#
#         # 只取第一个检测目标（飞机）
#         keypoints = result.keypoints.xy.cpu().numpy()[0]  # (8, 2)
#
#         # =========================
#         # 4. 绘制关键点
#         # =========================
#
#         for i, (x, y) in enumerate(keypoints):
#             x, y = int(x), int(y)
#
#             # 画圆点
#             cv2.circle(
#                 frame,
#                 (x, y),
#                 radius=5,
#                 color=KEYPOINT_COLORS[i],
#                 thickness=-1
#             )
#
#             # 标注关键点名称
#             cv2.putText(
#                 frame,
#                 KEYPOINT_NAMES[i],
#                 (x + 6, y - 6),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.45,
#                 KEYPOINT_COLORS[i],
#                 1,
#                 cv2.LINE_AA
#             )
#
#         # ---------- 写入输出视频 ----------
#         writer.write(frame)
#
#     # =========================
#     # 5. 释放资源
#     # =========================
#
#     cap.release()
#     writer.release()
#     print("\nProcessing finished.")
#     print(f"Output saved to: {VIDEO_OUTPUT}")
#
#
# # =========================
# # 6. 程序入口
# # =========================
#
# if __name__ == "__main__":
#     main()




#pnp+vedio
import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# 1. 基本配置
# ============================================================

MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main\Tracy\2025-11-19_21-30-03yolo11--pose\weights\best.pt"
VIDEO_INPUT = r"F:\copy_lenovo\XplaneDatasets\0720\normal\normal01.mp4"
VIDEO_OUTPUT = "output_pose_pnp.mp4"

KEYPOINT_NAMES = [
    "head",
    "left_wing",
    "right_wing",
    "left_engine",
    "right_engine",
    "left_gear",
    "right_gear",
    "central_gear"
]

KEYPOINT_COLORS = [
    (0, 0, 255),      # head
    (255, 0, 0),      # left_wing
    (0, 255, 0),      # right_wing
    (0, 165, 255),    # left_engine
    (128, 0, 128),    # right_engine
    (42, 42, 165),    # left_gear
    (203, 192, 255),  # right_gear
    (128, 128, 128)   # central_gear
]


# ============================================================
# 2. 相机内参（与你给的一致）
# ============================================================

fx = (1920 / 2) / np.tan(np.deg2rad(65 / 2))
fy = (1080 / 2) / np.tan(np.deg2rad(40.93 / 2))
cx, cy = 960, 540

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0,  0,  1]
], dtype=np.float64)

distCoeffs = np.zeros((5, 1), dtype=np.float64)


# ============================================================
# 3. 相机 / 跑道参数
# ============================================================

CAMERA_PITCH_DEG = 3.0

RUNWAY_MAG_HEADING = 269.1
MAG_DECLINATION = -0.8


# ============================================================
# 4. 机体坐标系下 3D 特征点（B 系：x前 y右 z下）
#    顺序必须与 YOLO 关键点一致
# ============================================================

object_points = np.array([
    [17.78,   0,      -0.67569],    # head
    [-3.8082, 17.095,  0.52299],    # left wing
    [-3.7994,-17.039,  0.46630],    # right wing
    [5.8739,  5.9016, -2.0516],     # left engine
    [5.8511, -5.9025, -2.0535],     # right engine
    [0.18349, 3.6416, -3.2156],     # left gear
    [0.18349,-3.6623, -3.2096],     # right gear
    [12.708,  0.0278, -3.5192],     # central gear
], dtype=np.float64)


# ============================================================
# 5. 主函数
# ============================================================

def main():

    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_INPUT)
    if not cap.isOpened():
        raise RuntimeError("Cannot open input video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = cv2.VideoWriter(
        VIDEO_OUTPUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # -------------------------------
    # 保存上一帧姿态（防止 PnP 失败）
    # -------------------------------
    prev_roll_xp = None
    prev_pitch_xp = None
    prev_yaw_xp = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ====================================================
        # 6. YOLO-Pose 推理
        # ====================================================

        result = model(frame, verbose=False)[0]

        if result.keypoints is None:
            writer.write(frame)
            continue

        kpts = result.keypoints.xy.cpu().numpy()[0]  # (8,2)

        # ====================================================
        # 7. 关键点有效性筛选（核心修复点）
        # ====================================================

        valid_mask = np.isfinite(kpts).all(axis=1)
        valid_img_pts = kpts[valid_mask]
        valid_obj_pts = object_points[valid_mask]

        roll_xp = prev_roll_xp
        pitch_xp = prev_pitch_xp
        yaw_xp = prev_yaw_xp

        # 至少 4 个点才能做 PnP
        if valid_img_pts.shape[0] >= 4:

            success, rvec, tvec = cv2.solvePnP(
                valid_obj_pts.astype(np.float64),
                valid_img_pts.astype(np.float64),
                K,
                distCoeffs,
                flags=cv2.SOLVEPNP_EPNP
            )

            if success:
                R_cb, _ = cv2.Rodrigues(rvec)

                # ====================================================
                # 8. 坐标系旋转链
                # ====================================================

                R_cam_to_enu = np.array([
                    [0, 0, 1],
                    [1, 0, 0],
                    [0, 1, 0]
                ])

                R_enu_to_ned = np.array([
                    [0, 1, 0],
                    [1, 0, 0],
                    [0, 0, -1]
                ])

                pitch_cam = np.deg2rad(CAMERA_PITCH_DEG)
                R_pitch = np.array([
                    [1, 0, 0],
                    [0, np.cos(pitch_cam), -np.sin(pitch_cam)],
                    [0, np.sin(pitch_cam),  np.cos(pitch_cam)]
                ])

                runway_true = RUNWAY_MAG_HEADING + MAG_DECLINATION
                runway_heading = np.deg2rad(runway_true)
                R_runway = np.array([
                    [ np.cos(runway_heading),  np.sin(runway_heading), 0],
                    [-np.sin(runway_heading),  np.cos(runway_heading), 0],
                    [ 0, 0, 1]
                ])

                R_bn = R_runway @ R_enu_to_ned @ R_cam_to_enu @ R_pitch @ R_cb

                # ====================================================
                # 9. 姿态角提取（ZYX）
                # ====================================================

                yaw = np.rad2deg(np.arctan2(R_bn[1, 0], R_bn[0, 0]))
                pitch = np.rad2deg(np.arcsin(-R_bn[2, 0]))
                roll = np.rad2deg(np.arctan2(R_bn[2, 1], R_bn[2, 2]))

                roll_xp = -roll
                pitch_xp = -pitch
                yaw_xp = (RUNWAY_MAG_HEADING + yaw) % 360.0

                prev_roll_xp = roll_xp
                prev_pitch_xp = pitch_xp
                prev_yaw_xp = yaw_xp

        # ====================================================
        # 10. 绘制关键点
        # ====================================================

        for i, (x, y) in enumerate(kpts):
            if np.isfinite(x) and np.isfinite(y):
                cv2.circle(frame, (int(x), int(y)), 5, KEYPOINT_COLORS[i], -1)
                cv2.putText(
                    frame,
                    KEYPOINT_NAMES[i],
                    (int(x) + 6, int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    KEYPOINT_COLORS[i],
                    1
                )

        # ====================================================
        # 11. 绘制姿态信息（右上角）
        # ====================================================

        x0, y0 = width - 360, 40
        dy = 28

        if roll_xp is not None:
            cv2.putText(frame, f"Roll : {roll_xp:7.2f} deg", (x0, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(frame, f"Pitch: {pitch_xp:7.2f} deg", (x0, y0+dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(frame, f"Yaw  : {yaw_xp:7.2f} deg", (x0, y0+2*dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        else:
            cv2.putText(frame, "PnP: insufficient keypoints",
                        (x0, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        writer.write(frame)

    cap.release()
    writer.release()
    print("Processing finished.")
    print("Output saved to:", VIDEO_OUTPUT)


if __name__ == "__main__":
    main()
