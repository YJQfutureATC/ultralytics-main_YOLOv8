from ultralytics import YOLO
import cv2
import numpy as np
from ultralytics.utils import DEFAULT_CFG
from datetime import datetime


def traindata():
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")  # 个人习惯, 用训练时间命名保存路径, 或者你自己自定义
    info=r'yolo11--pose'
    DEFAULT_CFG.save_dir = f"./Tracy/{time_str+info}"

    # 加载模型
    model = YOLO(r"yolo11n-pose.pt")  # 从头开始构建新模型
    # model = YOLO(r"F:\project\ultralytics-main\Tracy\2025-10-28_23-32-35yolov8--pose\weights\best.pt")  # 加载预训练模型（推荐用于训练）

    # Use the model
    results = model.train(data=r"Tracy.yaml",epochs=300,batch=10,lr0=0.05)  # 训练模型
    metrics = model.val()  # 在验证集上评估模型性能
    # results = model("https://ultralytics.com/images/bus.jpg")  # 预测图像
    # success = model.export(format="onnx")  # 将模型导出为 ONNX 格式1



if __name__ == '__main__':
   traindata()


