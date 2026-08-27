import numpy as np
import cv2
import math

# ==========================
# 1. 输入数据定义
# ==========================
points_2d = np.array([
    [1223.283582089552, 352.2388059701492],  # head
    [1361.5920398009948, 396.01990049751237],  # left_wing
    [1078.5074626865671, 392.5373134328358],  # right_wing
    [1170.5472636815919, 392.03980099502485],  # right_engine
    [1273.063973063973, 392.22222222222223],  # left_engine
    [1186.1952861952861, 420.84175084175087],  # right_gear
    [1253.8720538720538, 422.1885521885522],  # left_gear
    [1223.232323232323, 391.21212121212125],  # central_gear
], dtype=np.float64)

points_3d = np.array([
    [17.78, 0, -0.68],      # head
    [-3.80, 17.1, 0.50],    # left_wing
    [-3.80, -17.1, 0.50],   # right_wing
    [5.86, -5.90, -2.05],   # right_engine
    [5.86, 5.90, -2.05],    # left_engine
    [0.18, -3.65, -3.21],   # right_gear
    [0.18, 3.65, -3.21],    # left_gear
    [12.70, 0.028, -3.52]   # central_gear
], dtype=np.float64)

# ==========================
# 2. 虚拟相机参数计算
# ==========================
img_w, img_h = 2560, 1440
hfov = math.radians(65)
vfov = math.radians(40.93)
fx = img_w / (2 * math.tan(hfov / 2))
fy = img_h / (2 * math.tan(vfov / 2))
cx, cy = img_w / 2, img_h / 2
camera_matrix = np.array([[fx, 0, cx],
                          [0, fy, cy],
                          [0, 0, 1]], dtype=np.float64)
dist_coeffs = np.zeros(5)

print(f"Camera Matrix:\n{camera_matrix}\n")

# ==========================
# 3. 坐标系定义
# ==========================
# 机体系: X机头, Y左翼, Z垂直向上
# 相机系: X右, Y下, Z前（OpenCV默认）

# ==========================
# 4. 姿态估计（EPnP + RANSAC）
# ==========================
def rotationMatrixToEulerAngles(R):
    """旋转矩阵转欧拉角 (Roll, Pitch, Yaw)"""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0
    return np.degrees([roll, pitch, yaw])


best = None
best_err = 1e9

# 尝试不同轴翻转组合 (±1, ±1, ±1)
for flip_x in [1, -1]:
    for flip_y in [1, -1]:
        for flip_z in [1, -1]:
            try:
                pts3d_flipped = points_3d * np.array([flip_x, flip_y, flip_z])
                success, rvec, tvec, inliers = cv2.solvePnPRansac(
                    pts3d_flipped, points_2d, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_EPNP, reprojectionError=8.0, confidence=0.999, iterationsCount=200
                )
                if not success:
                    continue

                # 用ITERATIVE精化
                success2, rvec_refined, tvec_refined = cv2.solvePnP(
                    pts3d_flipped, points_2d, camera_matrix, dist_coeffs,
                    rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
                )
                if not success2:
                    continue

                R, _ = cv2.Rodrigues(rvec_refined)
                roll, pitch, yaw = rotationMatrixToEulerAngles(R)

                # 重新投影误差
                reprojected, _ = cv2.projectPoints(pts3d_flipped, rvec_refined, tvec_refined, camera_matrix, dist_coeffs)
                err = np.mean(np.linalg.norm(points_2d - reprojected.squeeze(), axis=1))

                if err < best_err:
                    best_err = err
                    best = (flip_x, flip_y, flip_z, roll, pitch, yaw, err)

            except Exception as e:
                print(f"[WARN] Flip ({flip_x},{flip_y},{flip_z}) failed: {e}")

# ==========================
# 5. 结果输出
# ==========================
if best is None:
    print("❌ 未找到任何有效解，请检查输入点或相机参数。")
else:
    fx, fy, fz, roll, pitch, yaw, err = best
    print(f"\n✅ 最优坐标轴翻转组合: (x={fx}, y={fy}, z={fz})")
    print(f"Estimated Euler Angles (deg):")
    print(f"  Roll:  {roll:.3f}")
    print(f"  Pitch: {pitch:.3f}")
    print(f"  Yaw:   {yaw:.3f}")
    print(f"Mean reprojection error: {err:.3f} px")

    # ==========================
    # 6. 误差对比
    # ==========================
    true_roll, true_pitch, true_yaw = 0.061, 5.5206, 269.0
    err_roll = abs(roll - true_roll)
    err_pitch = abs(pitch - true_pitch)
    err_yaw = abs((yaw - true_yaw + 180) % 360 - 180)  # 修正角度环绕

    print("\n=== 与真实姿态对比 ===")
    print(f"真实角度: Roll={true_roll:.3f}, Pitch={true_pitch:.3f}, Yaw={true_yaw:.3f}")
    print(f"估计角度: Roll={roll:.3f}, Pitch={pitch:.3f}, Yaw={yaw:.3f}")
    print(f"误差: ΔRoll={err_roll:.3f}°, ΔPitch={err_pitch:.3f}°, ΔYaw={err_yaw:.3f}°")
