# 旧研究资料归档

此目录保存实时六自由度内核重构前的实验代码和可复现实验产物，避免根目录继续混放
在线代码、训练脚本、临时图像和验证CSV。

- `legacy_pose_experiments/`：早期PnP、关键点、训练和诊断脚本，以及原`esti_Pose`实验目录；
- `legacy_validation_artifacts/`：旧关键点缓存、姿态CSV、消融JSON和对比图。

这些文件不进入`aircraft_pose_real_time.py`的新在线执行路径，但没有删除，可用于论文追溯。
新的每次运行结果统一保存到`results/YYYYMMDD_NNN/`。
