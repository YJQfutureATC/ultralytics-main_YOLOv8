import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import cv2
from ultralytics import YOLO


# =========================
# 1. 基本配置
# =========================

MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2026-04-08_16-05-26AAA_LightDFF__GCNPosefull\weights\best.pt"
IMAGE_DIR = r'F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\special_dataset_yolov8\val\images'
LABEL_DIR = r'F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\special_dataset_yolov8\val\labels'  # 存放 .txt 文件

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
NUM_KEYPOINTS = len(KEYPOINT_NAMES)


# =========================
# 2. 读取 YOLO 姿态标注 .txt 文件
# =========================

def load_gt_keypoints(txt_path, img_w, img_h):
    """
    从 YOLO 姿态标注的 .txt 文件中读取关键点（像素坐标）
    格式假设：class_id x_center y_center w h kpt1_x kpt1_y kpt1_vis kpt2_x kpt2_y kpt2_vis ...
    所有坐标均为归一化到[0,1]的值。
    返回 dict: {keypoint_name: np.array([x, y])}
    """
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"GT file not found: {txt_path}")

    with open(txt_path, "r") as f:
        lines = f.readlines()

    if not lines:
        raise RuntimeError(f"Empty GT file: {txt_path}")

    # 只取第一行（假设一张图中只有一个标注目标）
    parts = lines[0].strip().split()
    if len(parts) < 5 + NUM_KEYPOINTS * 3:
        raise RuntimeError(
            f"Unexpected format in {txt_path}. Expected at least {5 + NUM_KEYPOINTS * 3} values, got {len(parts)}."
        )

    # 前5个为 class, x_center, y_center, w, h
    class_id = int(float(parts[0]))
    # 后面每 3 个一组：(x, y, visibility)
    kpt_data = parts[5:]  # 从索引 5 开始是关键点数据

    gt_points = {}
    for idx, name in enumerate(KEYPOINT_NAMES):
        i = idx * 3
        x_norm = float(kpt_data[i])
        y_norm = float(kpt_data[i + 1])
        # 可见性值未使用，但保留校验
        vis = int(float(kpt_data[i + 2]))

        # 转换为像素坐标
        x_pix = x_norm * img_w
        y_pix = y_norm * img_h
        gt_points[name] = np.array([x_pix, y_pix], dtype=np.float32)

    return gt_points


# =========================
# 3. YOLO-Pose 推理获取关键点
# =========================

def infer_keypoints(model, image_path):
    """
    使用 YOLO11-Pose 模型推理单张图片
    返回 ndarray: shape = (8, 2)
    """
    results = model(image_path, verbose=False)

    # 只取置信度最高的一个目标（飞机）
    result = results[0]

    if result.keypoints is None or result.keypoints.xy is None:
        raise RuntimeError(f"No keypoints detected in {image_path}")

    # keypoints.xy: (num_objects, num_kpts, 2)
    kpts = result.keypoints.xy.cpu().numpy()
    # 默认只有一个飞机
    return kpts[0]   # (8, 2)


# =========================
# 4. 主评估流程
# =========================

def main():
    # 加载模型
    model = YOLO(MODEL_PATH)

    # 自动获取所有图片文件（支持常见图像格式）
    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
    image_paths = sorted(image_paths)  # 按文件名排序，保证结果可复现

    if not image_paths:
        raise FileNotFoundError(f"No image files found in {IMAGE_DIR}")

    num_images = len(image_paths)
    print(f"Found {num_images} images to process.")

    # 保存误差: shape = (num_images, num_keypoints)
    errors = np.full((num_images, NUM_KEYPOINTS), np.nan, dtype=np.float32)

    for idx, image_path in enumerate(image_paths):
        # 根据图片名构造对应的 .txt 标签路径
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        txt_name = base_name + ".txt"
        label_path = os.path.join(LABEL_DIR, txt_name)

        print(f"Processing {idx+1}/{num_images}: {os.path.basename(image_path)}")

        if not os.path.exists(label_path):
            print(f"  Warning: {label_path} not found, skipping this image.")
            continue

        # 读取图像尺寸用于 GT 坐标反归一化
        img = cv2.imread(image_path)
        if img is None:
            print(f"  Warning: cannot read image {image_path}, skipping.")
            continue
        img_h, img_w = img.shape[:2]

        # 1. 推理预测关键点
        try:
            pred_kpts = infer_keypoints(model, image_path)
        except Exception as e:
            print(f"  Error during inference: {e}, skipping.")
            continue

        # 2. 读取 GT 关键点
        try:
            gt_kpts_dict = load_gt_keypoints(label_path, img_w, img_h)
        except Exception as e:
            print(f"  Error reading GT: {e}, skipping.")
            continue

        # 3. 计算每个关键点的像素误差
        for k, name in enumerate(KEYPOINT_NAMES):
            if name not in gt_kpts_dict:
                raise KeyError(f"Missing keypoint {name} in {txt_name}")

            gt_xy = gt_kpts_dict[name]
            pred_xy = pred_kpts[k]

            # 欧氏距离（像素误差）
            error = np.linalg.norm(pred_xy - gt_xy)
            errors[idx, k] = error

    # 移除未处理的行（即全为 NaN 的行），以便绘图
    valid_mask = ~np.all(np.isnan(errors), axis=1)
    errors = errors[valid_mask]
    valid_indices = np.where(valid_mask)[0] + 1  # 1-based index for x-axis

    if errors.shape[0] == 0:
        print("No valid keypoints were processed. Exiting.")
        return

    print(f"Successfully processed {errors.shape[0]} images.")

    # =========================
    # 5. 绘制误差曲线（每张图的每个关键点误差）
    # =========================

    plt.figure(figsize=(10, 6))

    colors = [
        "red", "blue", "green", "orange",
        "purple", "brown", "pink", "gray"
    ]

    for k, name in enumerate(KEYPOINT_NAMES):
        plt.plot(
            valid_indices,
            errors[:, k],
            marker="o",
            linewidth=2,
            color=colors[k],
            label=name
        )

    plt.xlabel("Image Index")
    plt.ylabel("Absolute Pixel Error (px)")
    plt.ylim(0, max(20, np.nanmax(errors) + 5))  # 动态上限
    plt.xticks(valid_indices)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.title(f"Keypoint Pixel Error on Test Set ({errors.shape[0]} images)")

    plt.tight_layout()
    plt.show()

    # =========================
    # 6. 关键点平均像素误差统计图
    # =========================

    mean_errors = np.mean(errors, axis=0)  # shape = (8,)

    plt.figure(figsize=(10, 5))

    bar_colors = [
        "red", "blue", "green", "orange",
        "purple", "brown", "pink", "gray"
    ]

    plt.bar(
        KEYPOINT_NAMES,
        mean_errors,
        color=bar_colors
    )

    plt.ylabel("Mean Pixel Error (px)")
    plt.xlabel("Keypoint Type")
    plt.ylim(0, max(20, np.max(mean_errors) + 3))
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.title(f"Average Pixel Error of Each Keypoint ({errors.shape[0]} Images)")

    # 在柱子上方标数值
    for i, v in enumerate(mean_errors):
        plt.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.show()


# =========================
# 7. 程序入口
# =========================

if __name__ == "__main__":
    main()