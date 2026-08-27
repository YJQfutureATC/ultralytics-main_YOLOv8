# 精简型航空器实时六自由度位姿内核

面向监控软件、风险模块和GUI开发人员的完整交付接口说明见
[`SOFTWARE_INTEGRATION_GUIDE.zh-CN.md`](SOFTWARE_INTEGRATION_GUIDE.zh-CN.md)。

本目录只负责“视频帧 → 8 个关键点 → 六自由度位姿与质量状态”。监控界面、
场外接地风险映射、时间片风险百分数和 5 秒预警均不在本模块内。

## 在线链路

1. YOLO-Pose 按配置中的固定顺序输出 8 个关键点；
2. 以 `0.50 → 0.40 → 0.30` 逐级降低置信度门限，最终仍不足 4 点则无测量；
3. 每帧仅执行一次自适应阈值 `RANSAC + SQPnP`，保留 OpenCV 返回的真实内点；
4. 内点不少于 6 个时进行一次 LM 条件精化；
5. 质量门只检查输入有限性、PnP有限结果、真实内点数和正深度；重投影RMSE仅诊断；
6. 旋转用 SO(3) 测地线插值（等价于两姿态 SLERP），平移用指数平滑；
7. 检测中断后仅保持最近测量 0.2 秒，随后输出 `invalid`，不做速度外推。

`PoseEstimator.process_frame(frame, source_timestamp_s)` 是单帧接口；
`VideoPoseRunner.run(video_path, output_rate_hz=30)` 是流式迭代器。60 FPS 视频默认
处理偶数帧并按源时间输出 30 Hz；`evaluation_mode=True` 时处理全部帧。

## 坐标与位置定义

- 机体系：FLU（x 向机头、y 向左翼、z 向上）；`[0,0,0]` 是 Blender A320
  体积质心/CG。
- NED 姿态：输出滚转、俯仰和真北航向，航向范围为 `[0,360)`。
- 跑道系：x 沿着陆方向，y 向右，z 向下，跑道入口为原点。
- `cross_track_m`：CG 跑道横向位置，跑道右侧为正。
- `height_above_runway_m`：CG 相对跑道平面高度，向上为正。
- `slant_range_m`：相机光心至 CG 的三维直线距离。
- `runway_x_m`：CG 在跑道 x 轴的位置；入口外的进近方向通常为负。
- `distance_to_threshold_m = -runway_x_m`：距跑道入口纵向距离，入口外为正。

默认配置仅复现现有 `normal08` 实验参数。相机内参、畸变、相机相对跑道位置和
真航向必须重新标定后，才可以声明位置精度达到最终验收指标。

## 命令

```powershell
# 默认 60 → 30 Hz，先预热3次，实时打印并逐行写入results/日期_序号
python -m aircraft_pose run

# 显式选择后端，便于 TensorRT/PyTorch 一致性验证
python -m aircraft_pose run --backend pytorch
python -m aircraft_pose run --backend tensorrt

# 处理所有视频帧，用于离线评估
python -m aircraft_pose run --all-frames

# 可选输出原始/平滑 4×4 矩阵
python -m aircraft_pose run --legacy-matrices

# 完全关闭视频结束后的真值测试、误差统计和误差曲线
python -m aircraft_pose run --no-offline-test

# 不逐帧打印（CSV仍实时刷新）
python -m aircraft_pose run --quiet

# 按时间戳插值真值并分距离段评估
python -m aircraft_pose evaluate pose_output.csv ground_truth.csv

# YOLO 只运行一次，随后在完全相同关键点上做消融
python -m aircraft_pose cache-keypoints --output keypoints_cache.npz
python -m aircraft_pose ablate keypoints_cache.npz --ground-truth ground_truth.csv
```

旧命令入口 `python aircraft_pose_real_time.py ...` 已转接至同一精简内核。旧文件中的
实验类仍可被导入，但不再进入在线执行路径。

## 每次运行的结果

默认自动创建`results/YYYYMMDD_NNN/`，避免再次出现命令要求输出文件、实际文件名却
不一致的问题。目录包含：

- `pose_estimates.csv`：实时精简结果，每产生一条`PoseEstimate`立即写入并刷新；
- `diagnostic_matrices.csv`：仅在`--legacy-matrices`启用时生成；
- `runtime_summary.json`、`latency_curves.png`：吞吐、内存和逐帧耗时；
- `evaluation_metrics.json`、`aligned_errors.csv`和误差曲线：仅离线测试启用且真值存在时生成；
- `config_snapshot.yaml`、`run_manifest.json`：本次配置和输入/输出路径。

`VideoPoseRunner.run()`本身就是逐条订阅接口。后续风险模块应在循环中消费每一个
`PoseEstimate`；也可向`save_csv(..., subscribers=(callback,))`注册同步回调。

## MQTT 实时输出

启动运行命令时加上 `--mqtt-host` 即可把每帧 6D 数据发布为 JSON：

```bash
python -m aircraft_pose run --mqtt-host localhost --mqtt-port 1883 --mqtt-topic aircraft/pose/6d
```

本地测试接收端：

```bash
python -m aircraft_pose.mqtt_subscriber --host localhost --port 1883 --topic aircraft/pose/6d
```

接收端默认缓存最近 150 帧且最多 5 秒的数据窗口，并对当前帧做规则风险计算。
默认风险指标包括滚转、俯仰、相对跑道航向差和横向偏移；接收端会打印风险分数、
等级和触发原因。连续 5 帧 warning 或连续 3 帧 danger 时会确认报警，可用
`--alert-warning-frames` 和 `--alert-danger-frames` 调整。发送端和接收端的 topic 必须一致。
确认后的报警会发布到 `aircraft/risk/alert`，后端可以直接订阅这个 topic。

## 输出状态与性能统计

- `measured`：本帧产生通过质量门的新测量，`pose_age_s=0`；
- `held`：输出最近一次平滑位姿，并明确给出数据年龄；
- `invalid`：没有可用位姿，姿态和位置字段为 NaN；
- 原始姿态字段以 `raw_` 开头，未加前缀的姿态与位置字段为平滑结果；
- `reprojection_rmse_px` 只统计 RANSAC 内点；`all_point_reprojection_rmse_px`
  仅用于观察被剔除错误点，不作为否决条件；
- `selected_confidence_threshold`记录本帧实际采用的0.50/0.40/0.30门限；CSV同时
  保存8个原始关键点置信度；
- `source_rate_hz` 表示视频时间轴上的输出节拍，`output_rate_hz` 表示真实墙钟吞吐。
  `meets_30hz_100ms` 只在真实吞吐不低于 29.5 Hz 且总延迟 P95 不高于 100 ms
  时为真。
- `rss_start_mb / rss_peak_mb / rss_end_mb / rss_growth_mb` 用于完整视频运行时检查
  进程常驻内存是否持续增长；GPU 显存仍应结合 `nvidia-smi` 观察。

## 同步真值

新采集真值应使用 `ground_truth_schema.csv` 的字段。`timestamp_s` 必须来自与视频可
对齐的时钟；评估器按时间戳插值且不在真值时间范围外外推。X-Plane local XYZ 保留
用于追溯，建议采集程序同时基于同一跑道外参写出横偏、高度、斜距和距入口距离，
避免评估时再次引入坐标约定歧义。

现有`true_value/-5s_xplane_attitude.csv`已经加入`runway_x_m、runway_y_m、runway_z_m`
和`position_truth_valid`。当前XYZ为0且有效标识为0，因此不会被当成真实位置参与验收；
后续填入真实值并把对应行改为1即可启用位置误差。

## TensorRT与回退

`--backend tensorrt`会在加载YOLO前检查当前Python环境能否导入`tensorrt`，缺失时
直接给出明确错误。默认`auto`模式允许在TensorRT包缺失、引擎不兼容或引擎推理失败时
回退到配置中的PyTorch CUDA权重；CPU只用于显式诊断，不属于实时验收后端。

距离分段固定为 `2–1.5 km、1.5–1 km、1–0.5 km、0.5 km–接地点`。在重采真值完成
之前，性能和软件结构可以验证，但俯仰及三项位置精度不能标记为最终通过。
