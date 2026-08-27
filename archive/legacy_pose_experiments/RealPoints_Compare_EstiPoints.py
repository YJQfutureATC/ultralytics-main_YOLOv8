import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
import glob
from pathlib import Path
import cv2


class YOLOPoseEvaluator:
    def __init__(self, json_dir, img_dir, esti_dir):
        """
        初始化评估器

        参数:
        json_dir: JSON标注文件目录
        img_dir: 测试图像目录
        esti_dir: 估计结果目录
        """
        self.json_dir = json_dir
        self.img_dir = img_dir
        self.esti_dir = esti_dir

        # 定义关键点标签和顺序
        self.keypoint_labels = [
            "right_wing", "left_wing", "head",
            "right_gear", "left_gear", "right_engine",
            "left_engine", "central_gear"
        ]

        # 颜色配置
        self.colors = {
            'real': 'blue',
            'esti': 'red',
            'bbox_real': 'green',
            'bbox_esti': 'orange'
        }

    def load_real_data(self):
        """从JSON文件加载真实标注数据"""
        json_files = glob.glob(os.path.join(self.json_dir, "*.json"))

        real_data = {}

        for json_file in json_files:
            with open(json_file, 'r') as f:
                data = json.load(f)

            # 提取图像名
            img_name = Path(data["imagePath"]).stem

            # 初始化点数组 (8个点，每个点2个坐标)
            points = np.zeros((8, 2))

            # 提取检测框
            bbox = None

            # 遍历所有形状
            for shape in data["shapes"]:
                if shape["label"] == "aircraft" and shape["shape_type"] == "rectangle":
                    # 矩形框: [x1, y1, x2, y2]
                    pts = shape["points"]
                    bbox = [
                        pts[0][0], pts[0][1],  # 左上角
                        pts[1][0], pts[1][1]  # 右下角
                    ]
                elif shape["label"] in self.keypoint_labels:
                    # 关键点
                    idx = self.keypoint_labels.index(shape["label"])
                    points[idx] = shape["points"][0]  # 取点的坐标

            if bbox is not None:
                # 获取图像尺寸
                img_height = data["imageHeight"]
                img_width = data["imageWidth"]

                real_data[img_name] = {
                    "points": points,
                    "bbox": bbox,
                    "img_size": (img_width, img_height)
                }
            else:
                print(f"警告: {img_name} 没有检测框")

        print(f"已加载 {len(real_data)} 个样本的真实数据")
        return real_data

    def load_yolo_pose_results(self):
        """加载YOLO-POSE模型的估计结果"""
        # 假设估计结果以txt格式保存，文件名与图像名相同
        txt_files = glob.glob(os.path.join(self.esti_dir, "*.txt"))

        esti_data = {}

        for txt_file in txt_files:
            img_name = Path(txt_file).stem

            # 读取估计结果文件
            with open(txt_file, 'r') as f:
                lines = f.readlines()

            # 解析YOLO格式
            bbox = None
            keypoints = np.zeros((8, 2))

            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0:
                    # 检测框格式: class, x_center, y_center, width, height, conf, kp1_x, kp1_y, ..., kp8_x, kp8_y
                    if len(parts) == 22:  # 1(class) + 4(bbox) + 1(conf) + 16(keypoints) = 22
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        confidence = float(parts[5])

                        # 获取图像尺寸
                        img_path = os.path.join(self.img_dir, f"{img_name}.jpg")
                        if os.path.exists(img_path):
                            img = cv2.imread(img_path)
                            img_height, img_width = img.shape[:2]
                        else:
                            img_width, img_height = 1920, 1080

                        # 转换bbox到绝对坐标
                        x1 = (x_center - width / 2) * img_width
                        y1 = (y_center - height / 2) * img_height
                        x2 = (x_center + width / 2) * img_width
                        y2 = (y_center + height / 2) * img_height

                        bbox = [x1, y1, x2, y2]

                        # 解析关键点 (归一化坐标)
                        for i in range(8):
                            kp_x = float(parts[6 + i * 2])
                            kp_y = float(parts[7 + i * 2])
                            keypoints[i] = [kp_x * img_width, kp_y * img_height]

            esti_data[img_name] = {
                "points": keypoints,
                "bbox": bbox,
                "img_size": (img_width, img_height)
            }

        print(f"已加载 {len(esti_data)} 个样本的估计数据")
        return esti_data

    def create_keypoint_comparison(self, real_data, esti_data):
        """创建8个关键点的对比图"""
        # 收集所有图像的数据
        all_real_points = []
        all_esti_points = []

        img_names = list(real_data.keys())

        for img_name in img_names:
            if img_name in esti_data:
                all_real_points.append(real_data[img_name]["points"])
                all_esti_points.append(esti_data[img_name]["points"])

        # 转换为numpy数组
        real_points_array = np.array(all_real_points)  # shape: (n_images, 8, 2)
        esti_points_array = np.array(all_esti_points)  # shape: (n_images, 8, 2)

        # 创建8个子图 (2x4布局)
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('YOLO-POSE关键点估计对比 (真实值 vs 估计值)', fontsize=16, fontweight='bold')

        for i in range(8):
            row = i // 4
            col = i % 4

            ax = axes[row, col]

            # 提取第i个关键点的所有真实和估计坐标
            real_x = real_points_array[:, i, 0]
            real_y = real_points_array[:, i, 1]
            esti_x = esti_points_array[:, i, 0]
            esti_y = esti_points_array[:, i, 1]

            # 绘制散点图
            ax.scatter(real_x, real_y, s=80, c=self.colors['real'], alpha=0.7,
                       label='真实值', marker='o', edgecolors='black')
            ax.scatter(esti_x, esti_y, s=80, c=self.colors['esti'], alpha=0.7,
                       label='估计值', marker='^', edgecolors='black')

            # 绘制连接线
            for j in range(len(real_x)):
                ax.plot([real_x[j], esti_x[j]], [real_y[j], esti_y[j]],
                        'gray', alpha=0.3, linewidth=0.5)

            # 计算误差
            errors = np.sqrt((real_x - esti_x) ** 2 + (real_y - esti_y) ** 2)
            mean_error = np.mean(errors) if len(errors) > 0 else 0
            std_error = np.std(errors) if len(errors) > 0 else 0

            # 添加文本信息
            text_str = f'{self.keypoint_labels[i]}\n平均误差: {mean_error:.1f}px\n误差标准差: {std_error:.1f}px'
            ax.text(0.05, 0.95, text_str, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            # 设置标题和标签
            ax.set_xlabel('X坐标 (像素)')
            ax.set_ylabel('Y坐标 (像素)')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal', adjustable='box')

            # 添加图例（只在第一个子图添加）
            if i == 0:
                ax.legend(loc='upper right')

        # 调整布局
        plt.tight_layout()

        # 保存图像
        output_dir = "comparison_results"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "keypoints_comparison.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"关键点对比图已保存到: {output_path}")

        return real_points_array, esti_points_array

    def create_bbox_comparison(self, real_data, esti_data):
        """创建检测框的对比图"""
        # 收集所有图像的数据
        all_real_bboxes = []
        all_esti_bboxes = []

        img_names = list(real_data.keys())

        for img_name in img_names:
            if img_name in esti_data:
                if real_data[img_name]["bbox"] and esti_data[img_name]["bbox"]:
                    all_real_bboxes.append(real_data[img_name]["bbox"])
                    all_esti_bboxes.append(esti_data[img_name]["bbox"])

        if not all_real_bboxes or not all_esti_bboxes:
            print("警告: 没有足够的检测框数据")
            return

        # 转换为numpy数组
        real_bboxes = np.array(all_real_bboxes)
        esti_bboxes = np.array(all_esti_bboxes)

        # 创建检测框对比图
        fig, ax = plt.subplots(figsize=(12, 10))

        # 计算框的中心点
        real_centers_x = (real_bboxes[:, 0] + real_bboxes[:, 2]) / 2
        real_centers_y = (real_bboxes[:, 1] + real_bboxes[:, 3]) / 2
        esti_centers_x = (esti_bboxes[:, 0] + esti_bboxes[:, 2]) / 2
        esti_centers_y = (esti_bboxes[:, 1] + esti_bboxes[:, 3]) / 2

        # 计算框的面积
        real_areas = (real_bboxes[:, 2] - real_bboxes[:, 0]) * (real_bboxes[:, 3] - real_bboxes[:, 1])
        esti_areas = (esti_bboxes[:, 2] - esti_bboxes[:, 0]) * (esti_bboxes[:, 3] - esti_bboxes[:, 1])

        # 使用面积大小作为散点大小
        real_sizes = 50 + real_areas / 2000
        esti_sizes = 50 + esti_areas / 2000

        # 绘制中心点
        ax.scatter(real_centers_x, real_centers_y, s=real_sizes, c=self.colors['bbox_real'],
                   alpha=0.6, label='真实框中心', marker='s')
        ax.scatter(esti_centers_x, esti_centers_y, s=esti_sizes, c=self.colors['bbox_esti'],
                   alpha=0.6, label='估计框中心', marker='D')

        # 绘制一个示例框
        sample_idx = min(2, len(real_bboxes) - 1)
        real_bbox = real_bboxes[sample_idx]
        esti_bbox = esti_bboxes[sample_idx]

        # 绘制真实框
        rect_real = Rectangle((real_bbox[0], real_bbox[1]),
                              real_bbox[2] - real_bbox[0],
                              real_bbox[3] - real_bbox[1],
                              linewidth=2, edgecolor=self.colors['bbox_real'],
                              facecolor='none', alpha=0.5, linestyle='--')
        ax.add_patch(rect_real)

        # 绘制估计框
        rect_esti = Rectangle((esti_bbox[0], esti_bbox[1]),
                              esti_bbox[2] - esti_bbox[0],
                              esti_bbox[3] - esti_bbox[1],
                              linewidth=2, edgecolor=self.colors['bbox_esti'],
                              facecolor='none', alpha=0.5, linestyle=':')
        ax.add_patch(rect_esti)

        # 计算IoU和中心点误差
        ious = []
        center_errors = []

        for rb, eb in zip(real_bboxes, esti_bboxes):
            # 计算IoU
            x_left = max(rb[0], eb[0])
            y_top = max(rb[1], eb[1])
            x_right = min(rb[2], eb[2])
            y_bottom = min(rb[3], eb[3])

            if x_right < x_left or y_bottom < y_top:
                iou = 0
            else:
                intersection = (x_right - x_left) * (y_bottom - y_top)
                area_real = (rb[2] - rb[0]) * (rb[3] - rb[1])
                area_esti = (eb[2] - eb[0]) * (eb[3] - eb[1])
                union = area_real + area_esti - intersection
                iou = intersection / union if union > 0 else 0

            ious.append(iou)

            # 计算中心点误差
            center_error = np.sqrt(((rb[0] + rb[2]) / 2 - (eb[0] + eb[2]) / 2) ** 2 +
                                   ((rb[1] + rb[3]) / 2 - (eb[1] + eb[3]) / 2) ** 2)
            center_errors.append(center_error)

        mean_iou = np.mean(ious)
        mean_center_error = np.mean(center_errors)

        # 添加文本信息
        text_str = f'检测框对比\n平均IoU: {mean_iou:.3f}\n中心点平均误差: {mean_center_error:.1f}px\n样本数: {len(real_bboxes)}'
        ax.text(0.05, 0.95, text_str, transform=ax.transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 设置标题和标签
        ax.set_xlabel('X坐标 (像素)')
        ax.set_ylabel('Y坐标 (像素)')
        ax.set_title('YOLO-POSE检测框估计对比 (真实值 vs 估计值)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

        # 调整坐标轴比例
        ax.set_aspect('equal', adjustable='box')

        # 保存图像
        output_dir = "comparison_results"
        output_path = os.path.join(output_dir, "bbox_comparison.png")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"检测框对比图已保存到: {output_path}")

        return ious, center_errors

    def create_all_comparisons(self):
        """创建所有对比图"""
        print("=" * 60)
        print("开始处理YOLO-POSE评估")
        print("=" * 60)

        # 1. 加载数据
        print("\n1. 加载真实标注数据...")
        real_data = self.load_real_data()

        print("\n2. 加载估计结果...")
        esti_data = self.load_yolo_pose_results()

        if not esti_data:
            print("警告: 没有找到估计结果，请检查路径和文件格式")
            print("将使用模拟数据进行演示...")
            esti_data = self.create_mock_estimations(real_data)

        # 2. 创建关键点对比图
        print("\n3. 创建关键点对比图...")
        real_points, esti_points = self.create_keypoint_comparison(real_data, esti_data)

        # 3. 创建检测框对比图
        print("\n4. 创建检测框对比图...")
        ious, center_errors = self.create_bbox_comparison(real_data, esti_data)

        # 4. 计算统计指标
        print("\n5. 计算统计指标...")
        self.calculate_statistics(real_points, esti_points, ious, center_errors)

        # 5. 创建单张图像对比
        print("\n6. 创建单张图像对比...")
        self.create_single_image_comparisons(real_data, esti_data)

        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)

    def create_mock_estimations(self, real_data):
        """创建模拟估计数据用于演示"""
        esti_data = {}

        for img_name, data in real_data.items():
            # 添加一些随机噪声到真实值作为模拟估计
            noise_factor = 0.05  # 5%的噪声

            # 为关键点添加噪声
            img_width, img_height = data["img_size"]
            noisy_points = data["points"].copy()

            for i in range(8):
                noisy_points[i, 0] += np.random.normal(0, img_width * noise_factor)
                noisy_points[i, 1] += np.random.normal(0, img_height * noise_factor)

            # 为检测框添加噪声
            noisy_bbox = None
            if data["bbox"]:
                bbox = data["bbox"]
                noisy_bbox = [
                    bbox[0] + np.random.normal(0, img_width * noise_factor),
                    bbox[1] + np.random.normal(0, img_height * noise_factor),
                    bbox[2] + np.random.normal(0, img_width * noise_factor),
                    bbox[3] + np.random.normal(0, img_height * noise_factor)
                ]

            esti_data[img_name] = {
                "points": noisy_points,
                "bbox": noisy_bbox,
                "img_size": data["img_size"]
            }

        print("已创建模拟估计数据")
        return esti_data

    def calculate_statistics(self, real_points, esti_points, ious, center_errors):
        """计算统计指标"""
        # 关键点误差统计
        errors = np.sqrt(np.sum((real_points - esti_points) ** 2, axis=2))  # shape: (n_images, 8)

        print("\n" + "=" * 60)
        print("关键点误差统计 (像素):")
        print("=" * 60)

        for i in range(8):
            point_errors = errors[:, i]
            print(f"{i + 1:2d}. {self.keypoint_labels[i]:15s}: "
                  f"平均误差: {np.mean(point_errors):6.2f} ± {np.std(point_errors):5.2f}, "
                  f"最小: {np.min(point_errors):5.2f}, 最大: {np.max(point_errors):5.2f}")

        print(f"\n所有关键点总体统计:")
        print(f"   平均误差: {np.mean(errors):.2f} ± {np.std(errors):.2f} 像素")

        # 检测框统计
        if ious:
            print("\n" + "=" * 60)
            print("检测框统计:")
            print("=" * 60)

            print(f"平均IoU: {np.mean(ious):.4f} ± {np.std(ious):.4f}")
            print(f"最大IoU: {np.max(ious):.4f}, 最小IoU: {np.min(ious):.4f}")
            print(f"中位数IoU: {np.median(ious):.4f}")

            # 计算不同IoU阈值的召回率
            thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
            print(f"\nIoU阈值召回率:")
            for thresh in thresholds:
                recall = sum(iou >= thresh for iou in ious) / len(ious)
                print(f"  IoU ≥ {thresh}: {recall:.2%}")

        if center_errors:
            print(f"\n检测框中心点误差:")
            print(f"   平均误差: {np.mean(center_errors):.2f} ± {np.std(center_errors):.2f} 像素")
            print(f"   最大误差: {np.max(center_errors):.2f}, 最小误差: {np.min(center_errors):.2f}")

        # 保存统计结果到文件
        output_dir = "comparison_results"
        os.makedirs(output_dir, exist_ok=True)

        with open(os.path.join(output_dir, "statistics.txt"), 'w') as f:
            f.write("YOLO-POSE评估统计结果\n")
            f.write("=" * 60 + "\n\n")

            f.write("关键点误差统计 (像素):\n")
            f.write("-" * 60 + "\n")
            for i in range(8):
                point_errors = errors[:, i]
                f.write(f"{i + 1}. {self.keypoint_labels[i]}: "
                        f"平均误差: {np.mean(point_errors):.2f} ± {np.std(point_errors):.2f}\n")

            f.write(f"\n所有关键点总体平均误差: {np.mean(errors):.2f} ± {np.std(errors):.2f} 像素\n\n")

            if ious:
                f.write("检测框统计:\n")
                f.write("-" * 60 + "\n")
                f.write(f"平均IoU: {np.mean(ious):.4f} ± {np.std(ious):.4f}\n")

                for thresh in thresholds:
                    recall = sum(iou >= thresh for iou in ious) / len(ious)
                    f.write(f"IoU ≥ {thresh}: {recall:.2%}\n")

    def create_single_image_comparisons(self, real_data, esti_data):
        """为每张图像创建单独的对比可视化图"""
        output_dir = "comparison_results/single_images"
        os.makedirs(output_dir, exist_ok=True)

        for img_name in real_data.keys():
            if img_name in esti_data:
                # 读取图像
                img_path = os.path.join(self.img_dir, f"{img_name}.jpg")
                if os.path.exists(img_path):
                    img = cv2.imread(img_path)
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                else:
                    # 创建空白图像
                    img_width, img_height = real_data[img_name]["img_size"]
                    img_rgb = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255

                # 创建对比图
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
                fig.suptitle(f'图像: {img_name}', fontsize=16, fontweight='bold')

                # 左侧子图：原始图像 + 真实标注
                ax1.imshow(img_rgb)
                ax1.set_title('真实标注')
                ax1.axis('off')

                # 绘制真实检测框
                real_bbox = real_data[img_name]["bbox"]
                if real_bbox:
                    rect = Rectangle((real_bbox[0], real_bbox[1]),
                                     real_bbox[2] - real_bbox[0],
                                     real_bbox[3] - real_bbox[1],
                                     linewidth=2, edgecolor=self.colors['bbox_real'],
                                     facecolor='none', alpha=0.7)
                    ax1.add_patch(rect)

                # 绘制真实关键点
                real_points = real_data[img_name]["points"]
                for i, point in enumerate(real_points):
                    ax1.scatter(point[0], point[1], s=100, c=self.colors['real'],
                                marker='o', edgecolors='black', alpha=0.8)
                    ax1.text(point[0] + 15, point[1] + 15, self.keypoint_labels[i],
                             fontsize=8, color=self.colors['real'], fontweight='bold')

                # 中间子图：原始图像 + 估计结果
                ax2.imshow(img_rgb)
                ax2.set_title('估计结果')
                ax2.axis('off')

                # 绘制估计检测框
                esti_bbox = esti_data[img_name]["bbox"]
                if esti_bbox:
                    rect = Rectangle((esti_bbox[0], esti_bbox[1]),
                                     esti_bbox[2] - esti_bbox[0],
                                     esti_bbox[3] - esti_bbox[1],
                                     linewidth=2, edgecolor=self.colors['bbox_esti'],
                                     facecolor='none', alpha=0.7, linestyle='--')
                    ax2.add_patch(rect)

                # 绘制估计关键点
                esti_points = esti_data[img_name]["points"]
                for i, point in enumerate(esti_points):
                    ax2.scatter(point[0], point[1], s=100, c=self.colors['esti'],
                                marker='^', edgecolors='black', alpha=0.8)
                    ax2.text(point[0] + 15, point[1] + 15, self.keypoint_labels[i],
                             fontsize=8, color=self.colors['esti'], fontweight='bold')

                # 右侧子图：对比图（真实 vs 估计）
                ax3.set_title('对比图 (真实 vs 估计)')
                ax3.set_xlabel('X坐标 (像素)')
                ax3.set_ylabel('Y坐标 (像素)')

                # 绘制真实关键点
                for i, point in enumerate(real_points):
                    ax3.scatter(point[0], point[1], s=80, c=self.colors['real'],
                                marker='o', edgecolors='black', alpha=0.6)

                # 绘制估计关键点
                for i, point in enumerate(esti_points):
                    ax3.scatter(point[0], point[1], s=80, c=self.colors['esti'],
                                marker='^', edgecolors='black', alpha=0.6)

                # 绘制连接线
                for i in range(8):
                    ax3.plot([real_points[i, 0], esti_points[i, 0]],
                             [real_points[i, 1], esti_points[i, 1]],
                             'gray', alpha=0.4, linewidth=1)

                # 绘制检测框
                if real_bbox and esti_bbox:
                    # 真实框
                    rect_real = Rectangle((real_bbox[0], real_bbox[1]),
                                          real_bbox[2] - real_bbox[0],
                                          real_bbox[3] - real_bbox[1],
                                          linewidth=2, edgecolor=self.colors['bbox_real'],
                                          facecolor='none', alpha=0.5)
                    ax3.add_patch(rect_real)

                    # 估计框
                    rect_esti = Rectangle((esti_bbox[0], esti_bbox[1]),
                                          esti_bbox[2] - esti_bbox[0],
                                          esti_bbox[3] - esti_bbox[1],
                                          linewidth=2, edgecolor=self.colors['bbox_esti'],
                                          facecolor='none', alpha=0.5, linestyle='--')
                    ax3.add_patch(rect_esti)

                # 计算并显示误差
                keypoint_errors = np.sqrt(np.sum((real_points - esti_points) ** 2, axis=1))
                avg_keypoint_error = np.mean(keypoint_errors)

                # 计算IoU
                if real_bbox and esti_bbox:
                    # 计算IoU
                    x_left = max(real_bbox[0], esti_bbox[0])
                    y_top = max(real_bbox[1], esti_bbox[1])
                    x_right = min(real_bbox[2], esti_bbox[2])
                    y_bottom = min(real_bbox[3], esti_bbox[3])

                    if x_right >= x_left and y_bottom >= y_top:
                        intersection = (x_right - x_left) * (y_bottom - y_top)
                        area_real = (real_bbox[2] - real_bbox[0]) * (real_bbox[3] - real_bbox[1])
                        area_esti = (esti_bbox[2] - esti_bbox[0]) * (esti_bbox[3] - esti_bbox[1])
                        union = area_real + area_esti - intersection
                        iou = intersection / union if union > 0 else 0
                    else:
                        iou = 0

                    error_text = f"平均关键点误差: {avg_keypoint_error:.1f}px\nIoU: {iou:.3f}"
                else:
                    error_text = f"平均关键点误差: {avg_keypoint_error:.1f}px"

                ax3.text(0.05, 0.95, error_text, transform=ax3.transAxes,
                         fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

                ax3.grid(True, alpha=0.3)
                ax3.set_aspect('equal', adjustable='box')

                # 添加图例
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor=self.colors['real'], edgecolor='black', alpha=0.6, label='真实关键点'),
                    Patch(facecolor=self.colors['esti'], edgecolor='black', alpha=0.6, label='估计关键点'),
                    Patch(facecolor='none', edgecolor=self.colors['bbox_real'], linewidth=2, label='真实检测框'),
                    Patch(facecolor='none', edgecolor=self.colors['bbox_esti'], linewidth=2,
                          linestyle='--', label='估计检测框')
                ]
                ax3.legend(handles=legend_elements, loc='lower right')

                # 调整布局并保存
                plt.tight_layout()
                output_path = os.path.join(output_dir, f"{img_name}_comparison.png")
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                plt.close(fig)

                print(f"已保存: {output_path}")


def main():
    # 设置路径
    json_dir = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\enhancement_data\val\labels"  # JSON标注文件目录
    img_dir = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\enhancement_data\val\images"  # 测试图像目录
    esti_dir = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\enhancement_val_kypoints_erros"  # 估计结果目录

    # 创建评估器并运行
    evaluator = YOLOPoseEvaluator(json_dir, img_dir, esti_dir)
    evaluator.create_all_comparisons()


if __name__ == "__main__":
    main()