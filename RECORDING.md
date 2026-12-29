# 同步录像和离线回放

程序默认关闭录制。实机采集时加 `--record 输出根目录`，可与 `--headless` 同用。每次在根目录下独占新建 `ekf-<启动时Unix纳秒>/`，终端显示实际路径。Ctrl+C 或 SIGTERM 正常收尾。**录制不改变控制模式，默认配置会向云台发指令。** 只收反馈时请先在自己的配置中关闭 `gimbal.enabled`。

```sh
./build/imca_vision yaml/imca_vision.yaml --headless --record "$HOME/imca-runs"
```

| 开关 | 效果 |
|---|---|
| `--record DIR` | 保存无叠加的 BGR 画面为 `raw.mjpg`（Motion JPEG，质量 92，有损）和日志。优先于 `EKF_RECORD_DIR` |
| 仅设置 `EKF_RECORD_DIR=DIR` | 保留原有逐帧无损 PNG + JSON 模式 |
| `EKF_RECORD_METADATA_ONLY=1` | 两种模式都只记录主帧元数据，不复制主帧图像。GUI 原有的预览截图独立运行 |
| `EKF_RECORD_IMAGE_EVERY=N` | 正整数，默认 1。仅保存 `sequence % N == 0` 的图像，仍记录处理结果 |
| `IMCA_TRACK_TRACE=/path/trace.txt` | 独立的同步追加式文本诊断，可单独使用。按 seq、capture_ns 与录制对应 |

## 无硬件回放

```sh
cmake --build build --target recording_replay
# 将路径换成实际会话目录
run="$HOME/imca-runs/ekf-..."
./build/recording_replay "$run" --check
./build/recording_replay "$run"
```

`--check` 无窗口快速逐帧解码，检查视频索引、字节边界和单调时间。省略它会按首帧起算的采集时间差显示，Esc 退出。解码或 GUI 跟不上时会迟到。普通视频播放器会假定固定帧率，不能还原采集节奏。播放器不链接相机和控制器。

启用 `BUILD_TESTING=ON` 后可用下列命令离线生成独立测试会话（需 OpenCV videoio 支持 MJPEG 解码）。首个目录包含 4 帧，间隔 7、24、14 ms。后续会话验证抽样、仅日志、队列过载、文件写入及编码错误，故意触发的告警属预期。

```sh
cmake --build build --target video_recording_test
./build/video_recording_test yaml/imca_vision.yaml camera/mind_camera.cfg /tmp/imca-review
```

## 数据对应与丢帧

- 以 `frames.jsonl` 每行已提交的索引为准。`video_index` 从 0 连续计数，无视频帧为 JSON null。用 `int(byte_offset)` 定位 `raw.mjpg`，读取 `byte_count` 字节即一幅 JPEG。`record` 指向 `frames/*.json`，其视频序号为十进制字符串，未保存视频时省略。抽样或仅日志时见 `image_skip_reason`。
- `sequence` 是相机读取器成功取图分配的序号，`camera_ticks_100us` 是原始 SDK 计数。主机单调纳秒 `capture_steady_ns` 是相机计数映射的采集时刻，也是 EKF 的时间基准。相邻视频帧按此字段作差，保留缺帧间隔。`timestamp_ns` 是对应 Unix 纳秒，仅供跨日志定位。时间和 ID 字符串按整数读取，避免浮点丢精度。
- 只录主循环处理的帧。`events.jsonl` 中 `type=skip` 按序号和单调采集时间标记过期 age、非递增 non_increasing 和录制拥塞 queue_overflow。其余序号缺口可来自上游流水线只取最新帧，无法反推未送达的画面、IMU 或硬件漏采数。
- 主队列至多 8 个待执行任务，包含预览 CSV、截图和主帧。图像在叠加前独立深拷贝，编码写盘由后台线程执行，满时淘汰最旧任务。事件另有 512 条待处理缓存。正常排空后 `summary.json` 给出帧数、视频帧数、淘汰任务数和丢失事件数。若 dropped_events 非零，跳帧和控制事件可能不完整。检查磁盘空间和写入速度，必要时调大 N。
- 目录、编码或磁盘出错会在 stderr 告警，停止本次录制，视觉与控制继续。缺少 summary 时不能假定完整，异常退出可能留下临时文件或无索引的视频尾帧。配置快照包括 `config.yaml`、原路径 `config-source.txt`、相机参数 `mind_camera.cfg` 以及 `session.json` 中解析后的内参、畸变、外参（矩阵行优先）与 IMU 时间偏移。模型文件不复制。

## 逐帧 JSON 与异步事件

- 同步姿态见 `gimbal_pose.orientation_wxyz`，按 `pose_valid` 和 `sync_valid` 判断是否可用。缺失时省略对应对象，不能用最新包代替。时间查询 `imu_query_steady_ns = capture_steady_ns - imu_to_camera_offset_ns`。只对旋转插值或限时外推，`gimbal_motion` 保留前样本的 pitch/yaw/roll 角速度和角加速度（度/s、度/s²），设备时间为毫秒，received、synchronized、interpolation_end、orientation 为主机单调纳秒。前后样本、最新包与重置计数详见 [串口时间诊断](io/README.md)。不保存全部串口包。
- `camera_arrival_steady_ns` 是 SDK 返回时刻，`dt_s` 为实际滤波步长。`capture_to_tracking_ms` 覆盖采集至跟踪完成，另有推理、分类、位姿耗时。`processing_finished_timestamp_ns` 为渲染前记录时的 Unix 纳秒。
- `raw_detections`、`refined_detections` 包含像素框、角点、类别及置信度。后者与 `pnp` 按下标对应，缺少相机位姿时跳过求解。成功项依次形成 `measurements`，PnP 平移为米，旋转向量为弧度，重投影误差为像素。跟踪系采用米、秒、弧度。`pool.tracks` 提供轨迹 ID、生命周期、锁相状态、假设数、最优假设高度组及偏航、漏检次数、滑行时长和观测下标/槽位配对。`pool` 还含恢复、过期、合并和发散信息。`decision` 给出主轨、状态、瞄准模式、停控/重置标志及原因，`tracker` 是显示目标的 EKF 快照。
- 帧内 `gimbal` 是读取时最近的调度器快照，可能重复或来自旧帧。独立的 `events.jsonl` 中 `type=control` 按 `tick_steady_ns` 记录各控制周期，用 `source_sequence` 和 `source_unix_ns` 关联来源帧。无来源时为 0。来源帧可能已被录制队列丢弃。按时间和序号关联，不按行号拼接。
- `reference_rad` 为 MPC 参考轨迹首点，`command_rad` 为成功提交给串口发送队列的输出，`feedback_rad` 为控制器按最新 IMU 外推的反馈，均为 [yaw, pitch] 弧度，抬头为正，速率为 rad/s。参考起点、命令和入队时间带 unix_ns 后缀，IMU 采样映射与接收使用单调纳秒。未入队时省略命令。入队不保证串口写完或下位机执行。无反馈时 feedback_valid 为 0，忽略旧格式的零占位；缺省时间戳 0 表示不可用，非有限值记为 null 或省略。

### IMU 历史诊断

默认接收历史为 256 包，已有自定义 YAML 仍按其 serial_buffer_capacity 生效。每帧 JSON 和 IMCA_TRACK_TRACE 使用同一次查询锁内快照。imu_history_count 是当前连接已恢复时间段内仍保留的包数（含查询之后的包），imu_oldest_mapped_ns 是最老包映射的单调时钟纳秒，imu_oldest_age_ns 是查询减最老映射时间（负值表示查询早于整段历史），imu_history_span_ns 是最新减最老的纳秒跨度。无包、断连或恢复中四项均为 0，以包数区分单包零跨度。JSON 中纳秒值为十进制字符串，旧录制缺字段表示未知。50 ms 前样本年龄限制不变。
