# from ultralytics import YOLO
#
# def main():
#     # 1. 加载训练好的模型（请根据实际路径修改）
#     model = YOLO(r'F:\copy_lenovo\project\ultralytics-main\Tracy\2026-03-17_09-03-01Tracy_yolov8_enhancement_data\weights\best.pt')
#
#     # 2. 获取参数量（直接计算模型参数总数）
#     params = sum(p.numel() for p in model.model.parameters())
#     print(f"模型参数量 (Parameters): {params}")
#
#     # 3. 在验证集上进行评估
#     metrics = model.val(
#         data=r'F:\copy_lenovo\project\ultralytics-main\ultralytics\cfg\datasets\Tracy.yaml',
#         split='val',
#         batch=16,
#         imgsz=640,                     # 确保与训练时一致
#         conf=0.001,
#         iou=0.6,
#         device='cuda',
#         project='runs/pose',
#         name='val3'
#     )
#
#     # 4. 打印所需指标
#     print("\n========== 验证集结果 ==========")
#     print(f"精确率 (Precision): {metrics.box.mp:.4f}")
#     print(f"召回率 (Recall): {metrics.box.mr:.4f}")
#     print(f"mAP@0.5: {metrics.box.map50:.4f}")
#     print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
#     # 如果模型包含关键点输出，还会有关键点指标
#     if hasattr(metrics, 'pose'):
#         print(f"关键点 mAP@0.5: {metrics.pose.map50:.4f}")
#         print(f"关键点 mAP@0.5:0.95: {metrics.pose.map:.4f}")
#     print("==================================")
#
# if __name__ == '__main__':
#     main()

from ultralytics import YOLO
from ultralytics.models.yolo.pose import PoseValidator
from ultralytics.utils import ops
import torch
import csv
import numpy as np
from pathlib import Path
from torchvision.ops import box_iou

# ==================== 自定义验证器（增加像素误差统计）====================
class KeypointErrorPoseValidator(PoseValidator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.img_errors = []          # 每张图像的平均误差
        self.kpt_errors = []           # 将在init_metrics后初始化
        self.iou_thres = 0.5

    def init_metrics(self, model):
        super().init_metrics(model)
        nkpt = self.kpt_shape[0]
        self.kpt_errors = [[] for _ in range(nkpt)]

    def update_metrics(self, preds, batch):
        """先更新标准指标，再收集像素误差"""
        super().update_metrics(preds, batch)

        bs = len(batch["img"])
        for si in range(bs):
            # 获取该图像的真实值（已缩放到原始尺寸）
            pbatch = self._prepare_batch(si, batch)
            gt_boxes = pbatch["bboxes"]                     # (num_gt, 4) xyxy
            gt_kpts_raw = pbatch["keypoints"]               # (num_gt, K, 3) 或 (num_gt, K, 2)

            # 提取关键点坐标和可见性
            if gt_kpts_raw.shape[-1] == 3:
                gt_vis = gt_kpts_raw[..., 2] > 0
                gt_kpts = gt_kpts_raw[..., :2]
            else:
                gt_vis = torch.ones(gt_kpts_raw.shape[:2], dtype=torch.bool)
                gt_kpts = gt_kpts_raw

            # 获取该图像的预测
            pred = preds[si]
            if pred.keypoints is None or len(pred.keypoints) == 0:
                continue

            pred_boxes = pred.boxes.xyxy                     # (num_pred, 4)
            pred_kpts = pred.keypoints.xy                     # (num_pred, K, 2)

            # 将预测缩放到原始图像尺寸
            pred_boxes_scaled = ops.scale_boxes(
                batch["imgsz"], pred_boxes, batch["ori_shape"][si],
                ratio_pad=batch["ratio_pad"][si]
            )
            pred_kpts_scaled = ops.scale_coords(
                batch["imgsz"], pred_kpts, batch["ori_shape"][si],
                ratio_pad=batch["ratio_pad"][si]
            )

            if len(pred_boxes_scaled) == 0 or len(gt_boxes) == 0:
                continue

            # 计算IoU矩阵
            iou = box_iou(pred_boxes_scaled, gt_boxes)       # (num_pred, num_gt)
            iou_thres = getattr(self.args, 'iou', 0.5)

            # 收集所有大于阈值的(i,j)对
            iou_vals, pred_idxs, gt_idxs = [], [], []
            for i in range(iou.shape[0]):
                for j in range(iou.shape[1]):
                    if iou[i, j] >= iou_thres:
                        iou_vals.append(iou[i, j])
                        pred_idxs.append(i)
                        gt_idxs.append(j)

            matched_gt = set()
            matched_pred = set()
            img_kpt_errors = []

            if iou_vals:
                sorted_order = np.argsort(iou_vals)[::-1]
                for idx in sorted_order:
                    p_idx = pred_idxs[idx]
                    g_idx = gt_idxs[idx]
                    if g_idx not in matched_gt and p_idx not in matched_pred:
                        matched_gt.add(g_idx)
                        matched_pred.add(p_idx)

                        pred_kpt = pred_kpts_scaled[p_idx]
                        gt_kpt = gt_kpts[g_idx]
                        vis = gt_vis[g_idx]

                        for k in range(len(gt_kpt)):
                            if vis[k]:
                                dx = pred_kpt[k, 0] - gt_kpt[k, 0]
                                dy = pred_kpt[k, 1] - gt_kpt[k, 1]
                                error = torch.sqrt(dx*dx + dy*dy).item()
                                img_kpt_errors.append(error)
                                self.kpt_errors[k].append(error)

            if img_kpt_errors:
                avg_error = sum(img_kpt_errors) / len(img_kpt_errors)
                img_id = Path(batch["im_file"][si]).stem
                self.img_errors.append((img_id, avg_error, len(img_kpt_errors)))

    def finalize_metrics(self, *args, **kwargs):
        """验证结束后生成误差报表"""
        super().finalize_metrics(*args, **kwargs)
        self._generate_error_reports()

    def _generate_error_reports(self):
        save_dir = Path(self.save_dir)

        # 1. 每张图像的平均误差
        if self.img_errors:
            img_csv = save_dir / "image_keypoint_errors.csv"
            with open(img_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['image_id', 'avg_pixel_error', 'num_keypoints'])
                for img_id, avg_err, num in self.img_errors:
                    writer.writerow([img_id, f"{avg_err:.4f}", num])

        # 2. 每个关键点类别的误差
        if any(self.kpt_errors):
            kpt_csv = save_dir / "keypoint_category_errors.csv"
            kpt_ids = list(range(len(self.kpt_errors)))
            kpt_avgs = []
            with open(kpt_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['keypoint_id', 'avg_pixel_error', 'num_samples'])
                for k in kpt_ids:
                    errs = self.kpt_errors[k]
                    avg_err = sum(errs) / len(errs) if errs else 0.0
                    kpt_avgs.append(avg_err)
                    writer.writerow([k, f"{avg_err:.4f}", len(errs)])


# ==================== 主验证脚本 ====================
def main():
    # 1. 加载训练好的模型
    model = YOLO(r'F:\copy_lenovo\project\ultralytics-main\Tracy\2026-03-17_09-03-01Tracy_yolov8_enhancement_data\weights\best.pt')

    # 2. 打印参数量
    params = sum(p.numel() for p in model.model.parameters())
    print(f"模型参数量 (Parameters): {params}")

    # 3. 创建自定义验证器实例
    validator = KeypointErrorPoseValidator(
        args={
            'data': r'F:\copy_lenovo\project\ultralytics-main\ultralytics\cfg\datasets\Tracy.yaml',
            'split': 'val',
            'batch': 16,
            'imgsz': 640,
            'conf': 0.001,
            'iou': 0.6,
            'device': 'cuda',
            'project': 'runs/pose',
            'name': 'val3_with_errors',
            'save_json': False,
            'plots': False,
        }
    )

    # 4. 手动调用验证器（传入 PyTorch 模型）
    metrics = validator(model=model.model)   # 关键：传入 model.model

    # 5. 打印原有指标
    print("\n========== 验证集结果 ==========")
    print(f"精确率 (Precision): {metrics.box.mp:.4f}")
    print(f"召回率 (Recall): {metrics.box.mr:.4f}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    if hasattr(metrics, 'pose'):
        print(f"关键点 mAP@0.5: {metrics.pose.map50:.4f}")
        print(f"关键点 mAP@0.5:0.95: {metrics.pose.map:.4f}")
    print("==================================")

    # 6. 提示误差文件位置
    save_dir = Path('runs/pose/val3_with_errors')
    print(f"\n关键点像素误差表已保存至：")
    print(f"  - {save_dir / 'image_keypoint_errors.csv'}")
    print(f"  - {save_dir / 'keypoint_category_errors.csv'}")

if __name__ == '__main__':
    main()