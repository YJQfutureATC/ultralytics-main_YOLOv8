# 航空器实时六自由度位姿系统——软件交付与集成说明

文档版本：1.0  
对应代码日期：2026-08-26  
适用项目：`ultralytics-main_YOLOv8`  
面向对象：监控软件、数据通信、风险计算、预警显示和系统测试开发人员

## 1. 文档目的与系统边界

本模块完成以下在线功能：

```text
录制视频帧
  → YOLO-Pose航空器检测与8关键点识别
  → RANSAC + SQPnP六自由度测量
  → 条件LM精化
  → 相机/NED/跑道坐标转换
  → SE(3)因果平滑与短时保持
  → 每帧PoseEstimate
  → 控制台、实时CSV或后续风险模块
```

视频结束后，可选执行以下离线测试：

```text
本次实时CSV + X-Plane真值
  → 时间戳插值对齐
  → 姿态/位置误差
  → MAE、RMSE、P95、最大值
  → 误差和耗时曲线
```

当前已经实现：

- 现有录制视频输入；
- TensorRT或PyTorch关键点推理；
- 实时逐帧六自由度输出；
- 数据质量、状态和数据年龄；
- 实时CSV、运行统计和离线评估；
- 面向风险模块的Python逐条消费接口。

当前尚未实现：

- 场外接地概率模型；
- 未来0～5秒轨迹或接地点预测；
- 风险等级、告警保持和解除策略；
- GUI监控界面；
- RTSP、工业相机SDK和通用实时相机输入；
- 网络、共享内存、消息队列等跨进程传输适配器。

风险软件不得将当前模块理解为已经能输出“场外接地概率”。当前输出是带时效和质量标识的位姿数据流，风险映射是下游模块。

## 2. 运行环境与关键路径

推荐从项目根目录启动：

```text
F:\copy_lenovo\project\ultralytics-main_YOLOv8
```

推荐Python解释器：

```text
F:\copy_lenovo\project\ultralytics-main_YOLOv8\.venv-pose\python.exe
```

该环境由`deployment/setup_gpu_env.ps1`建立，包含Python 3.11、CUDA版PyTorch、OpenCV、SciPy、Pandas和TensorRT 10.x。当前目标设备为RTX 5060 Ti。

默认输入和模型：

| 项目 | 默认位置 |
|---|---|
| 录制视频 | `F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi` |
| PyTorch权重 | `Tracy\2025-11-19_21-30-03yolo11--pose\weights\best.pt` |
| TensorRT引擎 | `Tracy\2025-11-19_21-30-03yolo11--pose\weights\best_1280_fp16.engine` |
| 真值 | `true_value\-5s_xplane_attitude.csv` |
| 运行结果 | `results\YYYYMMDD_NNN` |

## 3. 代码组成与职责

| 文件 | 职责 |
|---|---|
| `aircraft_pose_real_time.py` | 旧程序兼容入口；命令行执行时转交新版CLI |
| `aircraft_pose/cli.py` | 命令解析、后端选择、结果目录和在线/离线总流程 |
| `aircraft_pose/config.py` | 配置数据类型、相对路径解析和合法性检查 |
| `aircraft_pose/core.py` | YOLO后端、PnP、滤波、`PoseEstimate`和单帧接口 |
| `aircraft_pose/geometry.py` | 相机、机体、NED和跑道坐标转换 |
| `aircraft_pose/runtime.py` | 视频解码、30 Hz调度、迭代器、CSV和性能统计 |
| `aircraft_pose/evaluation.py` | 时间戳对齐、误差指标、曲线和消融 |
| `aircraft_pose/artifacts.py` | 运行目录、JSON、配置快照和耗时图 |
| `aircraft_pose/default_config.yaml` | 当前normal08实验的统一配置 |

`aircraft_pose_real_time.py`中仍保留旧实验类以便研究追溯，但其旧在线流程不再执行。软件集成应直接依赖`aircraft_pose`包中的公开类。

## 4. 在线处理流程

### 4.1 视频调度

- 当前仅支持文件视频；
- 从OpenCV读取原始FPS和源时间戳；
- 正常模式使用`stride = round(source_fps/output_rate_hz)`；
- 当前60 FPS视频默认处理`0、2、4……`帧，输出30 Hz；
- `--all-frames`或`evaluation_mode=True`处理全部帧；
- 解码线程和推理线程通过容量为2的有界队列衔接，不会无限缓存视频帧；
- OpenCV时间戳无效或不递增时，退回`frame_id/source_fps`。

`source_timestamp_s`是下游唯一推荐的时序基准。风险时间窗必须依据时间戳，而不是假定每次回调间隔绝对等于1/30秒。

### 4.2 YOLO-Pose输出

关键点顺序固定，不允许模型、配置和下游程序各自重新排序：

| 索引 | 名称 |
|---:|---|
| 0 | 头部雷达罩中心`head` |
| 1 | 左翼尖`left_wing` |
| 2 | 右翼尖`right_wing` |
| 3 | 左发动机涡扇中心`left_engine` |
| 4 | 右发动机涡扇中心`right_engine` |
| 5 | 左起落架轮毂中心`left_gear` |
| 6 | 右起落架轮毂中心`right_gear` |
| 7 | 中心起落架轮毂中心`central_gear` |

YOLO输出原图坐标系下的二维像素坐标和置信度。缺失点的坐标为NaN，置信度置0。

### 4.3 关键点置信度选择

每帧按以下顺序选点：

1. 使用置信度不低于0.50的有限关键点；
2. 不足4点时降至0.40；
3. 仍不足4点时降至0.30；
4. 最终不足4点，当前帧无PnP测量。

阈值以下的关键点不会被强行加入。`selected_confidence_threshold`记录实际采用的阈值；无测量时通常记录最终下限0.30。

### 4.4 RANSAC、SQPnP和LM

每帧只运行一条生产求解链路：

```text
选中的2D/3D对应点
  → 计算像素跨度spread
  → 自适应RANSAC阈值（6～15 px）
  → solvePnPRansac(..., SOLVEPNP_SQPNP)
  → 使用OpenCV返回的真实内点
  → 内点≥6时solvePnPRefineLM
  → LM的内点RMSE不变差才采用
```

自适应RANSAC阈值：

```text
clip(6 + (300 - keypoint_spread_px) × 0.03, 6, 15)
```

生产质量门只保留：

- 输入关键点形状正确且有限；
- 选中点不少于4；
- PnP成功且`rvec/tvec`有限；
- RANSAC真实内点不少于4；
- 所有内点对应的三维点位于相机前方。

重投影RMSE仍输出，但不再进行第二次硬拒绝。姿态幅值、角速度、位置速度和“是否接近上一帧”也不用于拒绝，因此高质量异常姿态不会被连续性门误删。

### 4.5 坐标转换

#### OpenCV相机坐标C

- x：图像向右；
- y：图像向下；
- z：光轴向前。

#### 飞机模型坐标B_FLU

- x：向机头；
- y：向左翼；
- z：向上；
- `[0,0,0]`定义为Blender A320体积质心/CG。

#### 导航坐标NED

- x：真北；
- y：东；
- z：向下。

输出`roll_deg、pitch_deg、yaw_ned_deg`，其中真航向范围为`[0,360)`。

#### 跑道坐标R

- 原点：跑道入口；
- x：沿着陆方向；
- y：跑道右侧为正；
- z：向下为正。

位置字段关系：

```text
runway_y_m = cross_track_m
runway_z_m = -height_above_runway_m
distance_to_threshold_m = -runway_x_m
```

飞机仍在跑道入口外的进近方向时，`runway_x_m`通常为负，`distance_to_threshold_m`通常为正。

### 4.6 SE(3)因果滤波

- 旋转不直接平均欧拉角，而是在SO(3)上按相对旋转测地插值；
- 旋转时间常数默认50 ms；
- 平移指数平滑时间常数默认100 ms；
- 权重使用实际时间间隔：`alpha = 1-exp(-dt/tau)`；
- 不保存长历史窗口；
- 不估计速度；
- 不进行阻尼外推。

在30 Hz下，单次旋转更新约吸收48.7%的新测量，平移约吸收28.3%。滤波可减少抖动，但不能修正相机标定误差或系统性俯仰偏差。

### 4.7 检测中断

- 新测量成功：`measured`，`pose_age_s=0`；
- 测量失败但距最后测量不超过0.2秒：`held`；
- 超过0.2秒或从未有过有效测量：`invalid`。

`held`只重复最后一次有效平滑位姿，不表示飞机真实停止，也不能用于重新估计速度。超过0.2秒后不会外推或生成虚构姿态。

## 5. 配置文件说明

默认配置位于`aircraft_pose/default_config.yaml`。相对路径都以该YAML所在目录为基准解析。

### 5.1 顶层输入

| 配置 | 含义 |
|---|---|
| `source_path` | 默认视频文件路径 |

### 5.2 `camera`

| 配置 | 单位/格式 | 含义 |
|---|---|---|
| `image_width` | px | 标定图像宽度 |
| `image_height` | px | 标定图像高度 |
| `camera_matrix` | 3×3 | 相机内参矩阵`fx, fy, cx, cy` |
| `distortion_coefficients` | 4/5/8/12/14维 | OpenCV畸变参数 |
| `elevation_deg` | deg | 相机固定仰角 |
| `roll_deg` | deg | 相机安装滚转角 |

视频分辨率、裁剪、数字变焦、焦距或相机位置改变后，必须重新标定。不能只替换视频而继续使用旧相机参数声明位置精度。

### 5.3 `runway`

| 配置 | 含义 |
|---|---|
| `designator` | 跑道标识，仅用于说明 |
| `landing_heading_true_deg` | 着陆方向真航向 |
| `camera_view_heading_true_deg` | 相机光轴水平投影真航向 |
| `camera_position_runway_m` | 相机光心在跑道坐标中的XYZ |

### 5.4 `aircraft`

| 配置 | 含义 |
|---|---|
| `keypoint_names` | 模型八点顺序 |
| `model_points_flu_m` | 八点相对CG的FLU三维坐标，单位米 |
| `cg_flu_m` | 对外位置参考点，当前为`[0,0,0]` |

二维关键点顺序和三维点顺序必须一一对应，否则PnP可能返回数值看似有效但物理错误的位姿。

### 5.5 `solver`

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `mode` | `ransac_refine` | 生产模式；其他模式只建议消融 |
| `confidence_thresholds` | `[0.50,0.40,0.30]` | 关键点逐级阈值 |
| `ransac_iterations` | 300 | RANSAC最大迭代数 |
| `ransac_confidence` | 0.995 | RANSAC置信度 |
| `minimum_inliers` | 4 | 最少真实内点数 |
| `refine_minimum_inliers` | 6 | 启用LM的最少内点数 |

### 5.6 `filter`

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `rotation_time_constant_s` | 0.050 | 旋转平滑时间常数 |
| `translation_time_constant_s` | 0.100 | 平移平滑时间常数 |
| `maximum_hold_s` | 0.200 | 最后有效位姿最长保持时间 |

### 5.7 `inference`

| 配置 | 含义 |
|---|---|
| `model_path` | PyTorch `.pt`模型 |
| `engine_path` | TensorRT `.engine`模型 |
| `image_size` | YOLO推理尺寸，当前1280 |
| `object_confidence` | 航空器目标框置信度阈值 |
| `device` | `0`表示第一块GPU，`cpu`仅诊断 |
| `half` | PyTorch是否使用FP16 |
| `maximum_detections` | 每帧最大目标数，当前1 |
| `allow_pytorch_fallback` | auto模式下TensorRT失败时是否回退PyTorch |

显式命令`--backend tensorrt`不会回退，缺少`tensorrt`包或引擎不可用时快速失败。`--backend auto`按配置允许回退。

### 5.8 `runtime`

| 配置 | 含义 |
|---|---|
| `output_rate_hz` | 目标源时间输出频率 |
| `evaluation_mode` | 是否处理全部视频帧 |
| `print_each_estimate` | 是否逐条打印 |
| `flush_each_row` | CSV每行后是否刷新 |

### 5.9 `offline_test`

| 配置 | 含义 |
|---|---|
| `enabled` | 视频结束后是否评估 |
| `ground_truth_path` | 真值CSV |
| `zero_time_origins` | 对齐前是否分别将两组时间戳归零 |

### 5.10 `results`

| 配置 | 含义 |
|---|---|
| `root_directory` | 自动运行目录根路径 |
| `include_matrices` | 是否额外保存完整4×4矩阵诊断CSV |

## 6. 运行命令

在项目根目录的PowerShell或PyCharm Terminal中运行，不要输入到带`>>>`的Python控制台。

### 6.1 完整运行

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run --backend tensorrt
```

实时打印、逐行写CSV，视频结束后执行真值测试。

### 6.2 软件联调模式

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --no-offline-test
```

关闭真值评估，但保留实时位姿、CSV、运行统计和耗时曲线。

### 6.3 性能测试

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --no-offline-test `
  --quiet
```

### 6.4 全帧离线分析

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --all-frames `
  --quiet
```

### 6.5 自定义输入和配置

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --config .\configs\camera_02.yaml `
  --video "F:\data\landing_02.avi" `
  --ground-truth "F:\data\landing_02_truth.csv" `
  --backend tensorrt
```

### 6.6 PyTorch一致性测试

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run --backend pytorch --quiet
```

### 6.7 完整矩阵诊断

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --legacy-matrices `
  --quiet
```

### 6.8 独立重算已有CSV指标

```powershell
.\.venv-pose\python.exe -m aircraft_pose evaluate `
  .\results\20260824_002\pose_estimates.csv `
  .\true_value\-5s_xplane_attitude.csv `
  --output pose_evaluation.json
```

### 6.9 导出TensorRT引擎

```powershell
.\.venv-pose\python.exe -m aircraft_pose export-engine
```

导出参数固定为`batch=1、imgsz=1280、FP16、dynamic=False`。TensorRT引擎应在最终部署GPU和目标环境上重新生成，不应假定能跨硬件和TensorRT版本直接复用。

## 7. Python在线接口

### 7.1 单帧接口

```python
estimate = estimator.process_frame(frame_bgr, source_timestamp_s)
```

完整签名：

```python
PoseEstimator.process_frame(
    frame: numpy.ndarray,
    source_timestamp_s: float,
    *,
    frame_id: int | None = None,
    decode_ms: float = 0.0,
) -> PoseEstimate
```

要求：

- `frame`为OpenCV BGR图像；
- `source_timestamp_s`为图像采集/视频源时间，单位秒；
- 同一`PoseEstimator`必须顺序调用；
- 它包含滤波和保持状态，不应由多个视频流并发共享；
- 切换视频或重新开始一段序列前调用`estimator.reset()`。

### 7.2 视频迭代器

```python
from aircraft_pose import PoseEstimator, SystemConfig, VideoPoseRunner

config = SystemConfig.default()
estimator = PoseEstimator(config)
runner = VideoPoseRunner(estimator)
runner.warmup(config.source_path, iterations=3)

for pose in runner.run(config.source_path, output_rate_hz=30.0):
    consume_pose(pose)
```

`run()`是惰性迭代器，每次循环立即得到一条结果，不会先生成整段关键点或位姿列表。单独使用`run()`不会自动保存CSV。

### 7.3 CSV加同步订阅接口

```python
def on_pose(pose):
    risk_adapter.on_pose(pose)

summary = runner.save_csv(
    config.source_path,
    "results/manual/pose_estimates.csv",
    output_rate_hz=30.0,
    print_each_estimate=False,
    flush_each_row=True,
    subscribers=(on_pose,),
)
```

注意：当前`subscribers`是同步回调。回调执行时间会直接增加整个循环的墙钟时间，回调抛出的异常也会终止运行。原型联调可以使用；正式风险软件如果计算或通信可能阻塞，应使用有界异步适配器。

## 8. `PoseEstimate`数据契约

`PoseEstimate`表示单个源时间戳的一条结果。`VideoPoseRunner.run()`才表示连续序列。

### 8.1 标识和有效性

| Python字段 / CSV字段 | 类型 | 含义 |
|---|---|---|
| `frame_id` / `frame` | int | 原视频帧号 |
| `source_timestamp_s` | float | 源时间戳，秒 |
| `status` | enum/string | `measured/held/invalid` |
| `pose_valid` | bool | measured或held时为真 |
| `measurement_valid` | bool | 仅measured时为真 |
| `pose_age_s` | float | 距最后新测量的数据年龄 |
| `rejection_reason` | string | 当前帧无测量的原因 |

### 8.2 姿态

| 字段 | 单位 | 含义 |
|---|---:|---|
| `raw_roll_deg` | deg | 当前PnP原始滚转 |
| `raw_pitch_deg` | deg | 当前PnP原始俯仰 |
| `raw_yaw_ned_deg` | deg | 当前PnP原始NED真航向 |
| `roll_deg` | deg | 平滑滚转 |
| `pitch_deg` | deg | 平滑俯仰 |
| `yaw_ned_deg` | deg | 平滑NED真航向，`[0,360)` |
| `runway_relative_yaw_deg` | deg | 相对跑道方向航向差，`[-180,180)` |

`held`状态没有新的原始姿态，因此`raw_*`通常为NaN，但平滑姿态保持最后有效值。

### 8.3 位置

| 字段 | 单位 | 含义 |
|---|---:|---|
| `runway_x_m` | m | CG沿着陆方向的跑道纵向坐标 |
| `runway_y_m` | m | CG横向坐标，跑道右侧为正 |
| `runway_z_m` | m | CG跑道竖直坐标，向下为正 |
| `cross_track_m` | m | 与`runway_y_m`相同 |
| `height_above_runway_m` | m | CG相对跑道平面高度，向上为正 |
| `slant_range_m` | m | 相机光心到CG的三维直线距离 |
| `distance_to_threshold_m` | m | `-runway_x_m`，入口外通常为正 |

精简CSV中的位置是平滑位姿转换结果。原始位置当前未作为独立标量字段输出；如确需原始位置，可使用`raw_transform_camera_body_flu`经同一个`CoordinateConverter`转换，或在接口版本升级时增加显式`raw_runway_x/y/z_m`。

### 8.4 关键点和解算质量

| 字段 | 含义 |
|---|---|
| `object_confidence` | YOLO目标框置信度 |
| `mean_keypoint_confidence` | 8点有限置信度平均值 |
| `minimum_keypoint_confidence` | 8点有限置信度最小值 |
| `keypoint_0_confidence...keypoint_7_confidence` | 各固定顺序关键点置信度 |
| `selected_confidence_threshold` | 本帧采用的0.50/0.40/0.30门限 |
| `number_keypoints_used` | 送入PnP的点数 |
| `number_inliers` | RANSAC返回的真实内点数 |
| `keypoint_spread_px` | 选中点最大两两像素距离 |
| `reprojection_rmse_px` | RANSAC内点重投影RMSE |
| `all_point_reprojection_rmse_px` | 所有选中点RMSE，仅诊断 |
| `solver_method` | 实际求解方法 |
| `inference_backend` | `tensorrt_fp16`或`pytorch` |

RMSE没有生产硬阈值。下游可以结合距离、关键点数、内点比例和历史统计建立“数据质量分数”，但不得直接复用未经标定的固定RMSE阈值宣称风险概率。

### 8.5 耗时

| 字段 | 单位 | 含义 |
|---|---:|---|
| `decode_ms` | ms | 视频解码/调度时间 |
| `inference_ms` | ms | YOLO推理时间 |
| `pnp_ms` | ms | PnP和LM时间 |
| `filter_ms` | ms | SE(3)滤波时间 |
| `total_ms` | ms | 当前位姿链路总耗时 |

`total_ms`不包含尚未实现的风险计算、GUI刷新和外部网络通信。

### 8.6 常见拒绝原因

| 原因 | 说明 |
|---|---|
| `no_aircraft_detection` | YOLO未检测到航空器 |
| `insufficient_model_keypoints` | 模型输出的关键点数量不足 |
| `invalid_keypoint_shape` | 后端关键点数组形状错误 |
| `too_few_valid_keypoints` | 0.30门限下仍不足4点 |
| `sqpnp_failed` | OpenCV求解失败或返回非有限值 |
| `too_few_ransac_inliers` | RANSAC真实内点不足4 |
| `non_positive_depth` | 解算结果将内点放到相机后方 |

## 9. 状态处理规则——下游必须遵守

| 状态 | 风险模块建议 |
|---|---|
| `measured` | 更新位姿历史、趋势和接地点预测 |
| `held` | 可短时维持显示；不要把重复位姿当作新测量计算速度；降低数据质量 |
| `invalid` | 不输出“安全”；输出位姿不可用/风险不确定状态，等待新测量 |

推荐规则：

```python
if pose.status.value == "measured":
    update_motion_history(pose)
elif pose.status.value == "held":
    keep_display_only(pose, age_s=pose.pose_age_s)
else:
    report_sensor_unavailable()
```

不得仅按`pose_valid=True`就将held数据当成新观测追加到速度拟合窗口。

## 10. 与场外接地风险预警模块的接口

### 10.1 推荐模块边界

```text
PoseEstimator / VideoPoseRunner
        │  PoseEstimate，约30 Hz
        ▼
Pose-to-Risk Adapter
        │  单位、字段、状态和时间窗校验
        ▼
Trajectory / Touchdown Predictor
        │  未来0～5秒轨迹与接地点分布
        ▼
Off-runway Risk Mapper
        │  风险概率、置信度、原因
        ▼
Warning State Machine
        │  预警触发、保持、升级、解除
        ▼
GUI / 声光 / 网络输出
```

风险映射不得读取离线真值。真值只允许用于视频结束后的测试和阈值标定。

### 10.2 建议的风险输入

最低输入字段：

- `source_timestamp_s`；
- `status`和`pose_age_s`；
- `roll_deg、pitch_deg、yaw_ned_deg`；
- `raw_roll_deg、raw_pitch_deg、raw_yaw_ned_deg`；
- `runway_x_m、runway_y_m、runway_z_m`；
- `cross_track_m、height_above_runway_m、slant_range_m`；
- `number_keypoints_used、number_inliers`；
- `reprojection_rmse_px`；
- `total_ms`。

建议使用：

- 平滑位姿和位置：估计轨迹、变化趋势和接地点；
- 原始姿态：捕捉快速滚转、俯仰或航向异常；
- 状态、年龄和质量指标：评估风险结果可信度。

### 10.3 建议的未来风险输出契约

以下类型当前尚未在项目中实现，建议软件团队按此建立独立模块：

```python
from dataclasses import dataclass
from enum import Enum

class WarningLevel(str, Enum):
    UNAVAILABLE = "unavailable"
    NORMAL = "normal"
    CAUTION = "caution"
    WARNING = "warning"

@dataclass(frozen=True)
class RiskAssessment:
    source_timestamp_s: float
    input_pose_status: str
    input_pose_age_s: float
    prediction_horizon_s: float
    time_to_touchdown_s: float
    off_runway_probability: float
    predicted_touchdown_x_m: float
    predicted_touchdown_y_m: float
    predicted_touchdown_sigma_m: float
    data_quality: float
    warning_level: WarningLevel
    warning_active: bool
    reason: str
    processing_ms: float
```

接口建议：

```python
class RiskWarningProcessor:
    def process(self, pose: PoseEstimate) -> RiskAssessment:
        ...

    def reset(self) -> None:
        ...
```

风险概率、质量和标准差必须有清晰定义及标定数据，不能先填经验百分数再解释为统计概率。

### 10.4 同进程最小接入示例

```python
config = SystemConfig.default()
estimator = PoseEstimator(config)
runner = VideoPoseRunner(estimator)
risk = RiskWarningProcessor(...)

runner.warmup(config.source_path, 3)
for pose in runner.run(config.source_path, output_rate_hz=30.0):
    assessment = risk.process(pose)
    gui.update_pose(pose)
    gui.update_warning(assessment)
```

风险模块必须用`source_timestamp_s`维护滚动窗口。不能使用循环执行次数代替真实时间。

### 10.5 正式软件的异步建议

如果风险计算、数据库、网络或GUI可能阻塞，不要直接在同步subscriber内执行长任务。推荐：

- 位姿线程只产生数据；
- 位姿到风险使用容量1～2的有界队列；
- 实时模式队列满时替换最旧、优先处理最新位姿；
- 风险结果附带输入`source_timestamp_s`，GUI丢弃过时结果；
- 不允许无界队列积累历史帧；
- 所有线程停止时明确发送结束信号并保存日志。

### 10.6 时延预算

当前完整视频TensorRT验收：

- 源输出节拍：30 Hz；
- 实际离线处理吞吐：约45.8 Hz；
- 位姿总延迟P95：约38.9 ms；
- 位姿目标：P95不超过100 ms。

建议软件总预算：

| 环节 | P95预算 |
|---|---:|
| 采集、传输、解码 | 50 ms |
| 关键点和位姿内核 | 100 ms |
| 风险计算 | 50 ms |
| GUI、通信和告警 | 100 ms |
| 采集到告警总目标 | 300 ms |

“5秒预警”应定义为接地前的预测提前量，而不是允许程序延迟5秒才输出。建议分别统计1秒、3秒和5秒提前量下的召回率、误报率和首次稳定预警时刻。

## 11. GUI建议显示字段

实时主界面建议至少显示：

- 位姿链路在线/离线；
- measured、held、invalid状态灯；
- 数据年龄；
- 滚转、俯仰、真航向；
- 跑道横偏、CG高度、斜距、距入口距离；
- 关键点数/内点数；
- 重投影RMSE；
- 总延迟和后端；
- 风险模块状态、预测接地点、风险等级和预警原因。

显示层规则：

- held应使用不同颜色并显示年龄；
- invalid不得保留绿色“正常”状态；
- NaN显示为`--`，不得自动转成0；
- 风险结果时间戳落后当前位姿超过设定阈值时标记为过期；
- 真实飞行软件不得显示离线真值字段。

## 12. 每次运行结果

默认自动生成：

```text
results/YYYYMMDD_NNN/
├── pose_estimates.csv
├── runtime_summary.json
├── latency_curves.png
├── config_snapshot.yaml
├── run_manifest.json
├── aligned_errors.csv          # 离线测试开启时
├── evaluation_metrics.json     # 离线测试开启时
├── attitude_comparison.png     # 离线测试开启时
├── attitude_errors.png         # 离线测试开启时
└── position_errors.png         # 离线测试开启时
```

`pose_estimates.csv`在视频运行期间持续增长。其他统计和曲线在视频结束后生成。

`--no-offline-test`关闭后，只保留实时CSV、运行统计、耗时曲线、配置快照和运行清单。

## 13. 真值与离线验收

当前真值字段：

```text
frame_id,timestamp,roll_deg,pitch_deg,yaw_deg,
runway_x_m,runway_y_m,runway_z_m,position_truth_valid
```

真值按时间戳对齐，不按CSV行号直接匹配。`timestamp`当前为毫秒量级，评估器会识别单位并归零时间原点。

当前位置XYZ为占位0，且`position_truth_valid=0`，因此：

- 姿态误差可以计算；
- XYZ不会纳入指标；
- `position_errors.png`当前仅提示位置真值不可用；
- 不得宣称位置精度通过验收。

后续填入真实跑道XYZ并将对应行设为`position_truth_valid=1`后，评估器才计算位置误差。

目标指标：

- 各姿态角RMSE不超过1°；
- 各姿态角P95绝对误差不超过2°；
- 横偏和高度MAE不超过10 m；
- 斜距相对MAE不超过5%；
- 输出频率不低于30 Hz；
- 总延迟P95不超过100 ms。

当前normal08结果中滚转和航向达到姿态目标，俯仰RMSE约2.34°、P95约3.90°，尚未达到最终验收。该问题优先检查相机标定、安装仰角、时间同步和坐标约定，而不是通过滤波掩盖。

## 14. 故障处理

### 14.1 `SyntaxError: invalid syntax`

原因：把命令输入了带`>>>`的Python控制台。应在PyCharm Terminal、Command Prompt或PowerShell运行。

### 14.2 `No module named 'tensorrt'`

原因：当前Python解释器没有TensorRT。处理方式：

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run --backend tensorrt
```

或在其他CUDA环境显式使用：

```powershell
python aircraft_pose_real_time.py run --backend pytorch
```

### 14.3 模型或视频不存在

检查`default_config.yaml`中的`source_path、model_path、engine_path`。相对路径按配置文件目录解析，不按终端当前目录解析。

### 14.4 大量`invalid`

依次检查：

- 视频是否与训练目标一致；
- 目标框是否被检测；
- 八点顺序是否一致；
- 关键点是否经常低于0.30；
- 图像是否裁剪、缩放或改变分辨率；
- 相机内参是否匹配；
- `rejection_reason`分布；
- 关键点数、内点数和像素跨度。

### 14.5 有位姿但物理位置错误

重点检查：

- 相机内参和畸变；
- 相机安装仰角、滚转和真航向；
- 相机在跑道坐标中的位置；
- 跑道着陆方向真航向；
- A320三维点和CG定义；
- 左右关键点是否反序。

## 15. 软件集成约束与版本管理建议

- 下游按字段名读取，不依赖CSV列序；
- 对未知新增字段保持向前兼容；
- NaN不得替换成0；
- 姿态角单位统一为度，位置统一为米，时间统一为秒，耗时统一为毫秒；
- `PoseEstimator`是有状态对象，一路视频对应一个实例；
- 配置修改应保存快照并进入运行清单；
- 风险模块、GUI和通信模块分别记录自身P95延迟；
- 产品化前建议在对外消息中增加`schema_version、stream_id、sequence_id、processing_timestamp`；
- 产品化前建议为风险输出建立独立版本化数据类型，不直接把研究CSV当网络协议；
- 单元测试不得使用真值影响在线位姿；
- 任何阈值、滤波或坐标变更都应重新运行合成测试、完整视频和后端一致性测试。

## 16. 交付验收清单

### 位姿模块

- [ ] 推荐环境可导入PyTorch、TensorRT和OpenCV；
- [ ] 模型和默认视频可访问；
- [ ] TensorRT完成3次预热；
- [ ] 运行中CSV持续增长；
- [ ] measured/held/invalid行为符合0.2秒规则；
- [ ] 输出源节拍不低于30 Hz；
- [ ] 总延迟P95不超过100 ms；
- [ ] 无无界视频队列或持续内存增长。

### 软件接口

- [ ] GUI正确处理NaN和三个状态；
- [ ] 风险模块只在measured时更新运动历史；
- [ ] held不作为新速度测量；
- [ ] invalid不解释为安全；
- [ ] 全部时间窗依据`source_timestamp_s`；
- [ ] 风险计算P95不超过50 ms；
- [ ] 风险输出携带输入时间戳和数据质量；
- [ ] 离线真值不进入在线风险链路。

### 配置与标定

- [ ] 视频分辨率与相机标定一致；
- [ ] 相机内参、畸变和跑道外参有版本记录；
- [ ] 八个二维/三维关键点顺序完全一致；
- [ ] CG定义明确；
- [ ] 新位置真值标记`position_truth_valid=1`；
- [ ] 真值与视频时钟完成同步验证。

## 17. 推荐交付运行命令

算法和软件联调：

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --no-offline-test
```

性能验收：

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --no-offline-test `
  --quiet
```

精度测试：

```powershell
.\.venv-pose\python.exe .\aircraft_pose_real_time.py run `
  --backend tensorrt `
  --quiet
```

风险模块的推荐入口是`VideoPoseRunner.run()`产生的每条`PoseEstimate`，而不是等待视频结束后再读取整段结果。
