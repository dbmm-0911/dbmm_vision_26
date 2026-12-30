# IMCA Vision

实机视觉云台项目。迈德威视相机采集 BGR 图像，程序按采集时间对齐串口姿态，完成装甲板检测与分类、PnP 解算、目标关联和跟踪，再由 MPC 生成云台角度指令。

## 模块与数据流

- `imca_camera` 与 `hi229_serial` 负责采集和串口。每条流独立持有 `CaptureClock` 和 `CameraCoordinates`，后者位于 `imca_frames`，以首个有效同步帧的轴心为参考原点。帧间隔、姿态对齐与录像索引用单调时钟，UTC 时间戳用于记录和展示。
- `imca_detection` 封装检测、解码、精修和分类，推理后端依赖仅在此目标中声明。流水线与同步模式二选一，每帧只做一次检测。`imca_observation` 读取上一帧的只读先验，通过同一条精修、分类和 PnP 路径输出各类目标共享的观测。
- `imca_tracking_math` 提供通用 EKF 和板关联。`imca_outpost` 负责专项模型与关联参数、倾角及噪声约束、错高相位裁决和保活策略。等高模型复用单假设更新，错高模型在锁相前仅输出当前板的控制视图。缺少专项模型时沿用默认跟踪参数，前哨站 PnP 不借用车辆安装角。
- `imca_tracking` 中的 `TargetTracker` 管理类别纠错，`TrackPool` 统一分配观测、维护轨号和去重，`DecisionEngine` 统一仲裁主目标。前哨站跨超时边界恢复只能使用存活轨未认领的合格观测，轨池保活不会延长决策或控制时限。
- `imca_observation` 使用 `ObservationPipelineConfig` 和轻量的 `PriorTrackerEntry` 先验。`imca_vision_core` 保留原有链接入口，在 `src/observation_adapter.cpp` 中将 `AppConfig` 转为前端所需参数。前哨站与 PnP 求解器通过 `pnp_constraints.hpp` 共享约束数据。
- `imca_recording` 位于 `imca_observation`、`imca_tracking` 和 `imca_control` 之上，保存它们产生的帧、观测、轨迹和控制快照。独立的 `recording_replay` 只读取录像索引和 MJPEG，不链接采集、跟踪或控制模块。文件约定见 [录像说明](RECORDING.md)。

## 快速上手

在项目根目录执行命令。构建需要 CMake 3.18+、支持 C++20 的编译器、OpenCV（core、imgproc、imgcodecs、highgui、dnn、calib3d）、Eigen 3.4+、pkg-config、PangoCairo、线程库和 MindVision SDK。将 `MVSDK_ROOT` 换成包含 `include/CameraApi.h` 和对应架构库的 SDK 根目录。即使只构建离线工具，根项目配置时也会查找 SDK。

```sh
cmake -S . -B build -DMVSDK_ROOT=/path/to/MindVisionSDK -DCMAKE_BUILD_TYPE=Release \
  -DIMCA_WITH_TENSORRT_RTX=OFF -DIMCA_WITH_OPENVINO=OFF
cmake --build build --target imca_vision recording_replay -j6
```

### 实机运行

**默认配置会向云台发送角度指令。** 只接收姿态时，先将 [yaml/imca_vision.yaml](yaml/imca_vision.yaml) 中 `gimbal` 下的 `enabled` 设为 `0`。启动前检查相机和串口访问权限，并核对以下参数。

- 相机启动时加载 [camera/mind_camera.cfg](camera/mind_camera.cfg)，修改后重启生效。查看 `exposure` 段的自动曝光开关 `ae_enable` 和曝光时间 `exp_time`、`user_exposure_time`（单位 µs）。模拟增益 `analog_gain` 乘以相机 SDK 提供的 `fAnalogGainStep` 即为实际放大倍数。默认图像为 1280 × 1024，须与[相机内参](camera/mindvision_intrinsics.yml)匹配。
- `camera_input.serial_device` 默认为 `/dev/ttyACM0`，115200、8N1。反馈和控制共用串口，姿态历史默认保留 256 包，匹配时允许的最大样本年龄为 50 ms。待发队列（`serial_send_buffer_capacity`）默认容纳 8 包，满时覆盖最早的待发包。

```sh
# 有窗口，省略配置路径时使用项目默认 YAML
./build/imca_vision yaml/imca_vision.yaml
# 无窗口，按 Ctrl+C 或发送 SIGTERM 退出
./build/imca_vision yaml/imca_vision.yaml --headless
```

`--headless` 只关闭窗口，控制和录像开关独立生效。PnP 和跟踪在工作线程运行，GUI 主线程读取最新渲染结果，默认显示上限为 10 Hz。

## 检测与分类

在 YAML 中用 `detector.backend` 选择检测后端。模型路径相对 YAML 文件解析。编译时可同时启用三个后端，运行时只加载所选后端的检测模型。

| 后端 | 检测方式 | 配置 |
| --- | --- | --- |
| `tradition`（默认，省略时也使用） | 传统灯条配对，无需检测模型 | `light_bar.target_color` 默认为 `blue`，可选 `red` 或 `any` |
| `cuda` | TensorRT RTX 和 CUDA Runtime | `detector.cuda_engine_path` 指向 `.engine`，精度由引擎决定 |
| `openvino` | OpenVINO Runtime CPU 推理 | `detector.model_path` 指向 ONNX 或 IR XML，同名 BIN 与 XML 放在一起 |

分类器独立于检测后端。默认 `classifier.enabled: 1`，即使使用传统检测也会通过 OpenCV DNN 在 CPU 上加载 [LeNet5-focus.onnx](models/LeNet5-focus.onnx)。关闭分类器时，只有类别未知的候选才会用非 `unknown` 的 `classifier.fallback_target_class` 补全类别。

### 可选推理后端与离线测速

以下命令分别在已配置 SDK 的构建目录中启用对应后端。CUDA 需要 CUDA Toolkit 和 TensorRT RTX SDK，必要时加 `-DCUDAToolkit_ROOT=/usr/local/cuda`。将 `OpenVINO_DIR` 指向包含 `OpenVINOConfig.cmake` 的目录。

```sh
# 将 YAML 中的 detector.backend 设为 cuda
cmake -S . -B build -DIMCA_WITH_TENSORRT_RTX=ON -DTENSORRT_RTX_ROOT=/path/to/TensorRT-RTX
cmake --build build --target imca_vision tensorrt_inference_test -j6
./build/tensorrt_inference_test yaml/imca_vision.yaml

# 将 YAML 中的 detector.backend 设为 openvino
cmake -S . -B build -DIMCA_WITH_OPENVINO=ON -DOpenVINO_DIR=/path/to/openvino/cmake
cmake --build build --target imca_vision openvino_inference_test -j6
./build/openvino_inference_test yaml/imca_vision.yaml
```

`detector.input_width` 和 `input_height` 必须匹配模型输入。默认的 `armor_yolo11n_pose_960_fp16_rtx.engine` 和 `armor_yolo11n_pose_960_fp16.onnx` 使用 960 × 960。切换到 [models/](models/) 中的 `armor_yolo11n_pose_640_ov_fp32.xml` 或 `armor_yolo11n_pose_640_ov_int8.xml` 时，两项均改为 640。

两个测速目标需单独构建，不在 CTest 中。它们检查所选后端，用随机图像预热 5 帧后统计 50 帧平均前向耗时，不连接相机或串口，也不评估精度。

## 观测、跟踪与目标选择

[ObservationPipeline::process](observation/observation_pipeline.cpp) 原地精修候选角点。启用分类器时，它会写回类别和置信度，并从候选列表中移除图像区域无效、置信度不足或属于忽略类别的候选。随后结合只读的跟踪先验做 PnP，缺少相机位姿时不生成三维观测。调用方复用 `ObservationResult` 缓冲，重置跟踪参考坐标原点时调用 `reset()`。

- [track_pool](src/track_pool.cpp) 负责分配观测、建立和合并轨迹、清理过期轨迹。默认最多维护 4 条轨迹，普通目标连续命中 3 帧确认，前哨站在同一轨迹内累计命中 3 帧即可确认。
- [前哨站模型](src/target_tracker.cpp) 使用 `tracker_outpost` 的三块错高装甲板，半径 0.275 m，间隔 120°。按 0°、+120°、−120° 的顺序，高度偏移分别为 −0.102、+0.102、0 m。初始时分别假设观测来自三块板中的一块，随观测更新逐步锁相。
- [decision](src/decision_engine.cpp) 只从已确认轨迹中选择新主目标，默认优先前哨站。主动切换要求候选持续胜出 0.18 s，切换后冷却 0.30 s。遮挡时前哨站轨迹可保留 0.50 s，但主目标未锁相时失配超过 0.15 s、已锁相时超过 0.20 s 就停止跟随。

## 同步录像与离线回放

默认不录制。实机加 `--record DIR` 后，程序在指定目录中新建 `ekf-<启动时Unix纳秒>/`，保存无叠加的 `raw.mjpg`、采集时间、同步 IMU、逐帧识别跟踪结果和异步控制事件。**录制时默认仍会发送云台指令。**

```sh
# 实机录制，正常退出后再回放
./build/imca_vision yaml/imca_vision.yaml --headless --record ./runs

# 离线回放，将路径替换为终端打印的会话目录
run="./runs/ekf-..."
./build/recording_replay "$run" --check
./build/recording_replay "$run"
```

`--check` 无窗口解码并检查索引、字节边界和时间顺序。省略时按采集时间差播放，按 Esc 退出。回放无需相机或串口。仅设置 `EKF_RECORD_DIR` 时仍保存 PNG 和 JSON，`--record` 优先。

主帧、预览 CSV 和截图共用 8 个待执行任务的异步队列，满时丢弃最旧任务。正常退出会排空队列，写盘失败会告警并停止录制，视觉和控制继续运行。抽样、日志字段、丢帧排查及离线生成测试录像可查阅本地的 `RECORDING.md`。

## 离线回归测试

`BUILD_TESTING` 默认关闭。开启后还需要 OpenCV videoio（支持 MJPEG 解码）和伪终端所用的 libutil。测试覆盖模拟相机、伪串口、检测与分类、PnP、跟踪、控制和录像，无需连接实机。

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j6
(cd build && ctest --output-on-failure)
```

默认直瞄时飞行时间为零。`aim_actuator_test` 和 `control_scheduler_test` 均要求命中时刻晚于发射时刻，使用这份配置运行时会在相关断言处失败。

## 云台控制与离线计时

默认 `gimbal.aim.ballistic: 0`，按视线直瞄，不做弹道补偿。MPC 内部按 `[yaw, pitch]` 使用弧度，抬头时 Pitch 为正。串口反馈和指令均使用度，抬头时 Pitch 为负。发送时按 `[pitch, yaw]` 排列，Pitch 取反，Yaw 保持方向。

默认运动学 MPC 每 2 ms 调度一次（`gimbal.control_period_seconds: 0.002`，500 Hz）。`gimbal.dt` 是每个预测步的时长（秒），`gimbal.horizon` 是预测步数，预测时域为 `gimbal.dt × gimbal.horizon` 秒。首次跟踪和超时重捕获时从反馈初始化。连续跟踪且控制周期短于预测步长时，从上一条指令的角度和速度沿首段加速度推进一个控制周期。下位机负责角度闭环。控制周期以[主程序 YAML](yaml/imca_vision.yaml) 为准，[串口文档](io/README.md) 中的 50 ms（20 Hz）控制周期说明已过时。

`gimbal.command_delay_seconds` 是生成瞄准参考时额外提前的时间（秒），不改变控制调度周期。启用执行机构模型（`gimbal.actuator.enabled: 1`）时不再叠加这段提前量。

Yaw ±90° 和 Pitch ±40° 使用串口固定零位。当前相机适配层将底座姿态设为单位旋转，要求 IMU 零位与机械中位一致。底座独立旋转时需要额外的基座姿态或关节反馈。475°/s 与两轴加速度是规划约束，实际能力需实测。

启用 `BUILD_TESTING` 并构建后，设置 `IMCA_CONTROL_BENCH` 可让 [control_scheduler_test](tests/control_scheduler_test.cpp) 进入离线计时分支。每个场景运行 5 秒，固定姿态，每 10 ms 发布一次合成目标。模拟发送回调检查角度限位并记录指令间隔，不打开设备。计时结束后程序直接返回，跳过后续常规回归断言，包括飞行时间检查。

```sh
for mode in smooth step; do
    IMCA_CONTROL_BENCH=$mode EKF_CONTROL_CSV=build/$mode.csv \
        ./build/control_scheduler_test yaml/imca_vision.yaml
done
```

`smooth` 模拟横向往复，`step` 每 500 ms 在 ±1.35 rad 间切换。CSV 中 `sent_ns - control_unix_ns` 是进入调度后到模拟发送完成的时间，另加 `lateness_s` 可计入唤醒延迟。`skipped_ticks` 为累计跳过周期数。

### 线程与性能诊断

- 默认沿用系统调度。`EKF_CONTROL_CPU=2` 将控制线程绑定到指定逻辑 CPU，`EKF_CONTROL_FIFO_PRIORITY=20` 请求 FIFO 实时优先级，需要相应权限。将 `CONTROL` 替换为 `TRACKING`、`INFERENCE`、`CAPTURE` 或 `RECORDING` 可配置其他线程。
- `EKF_INLINE_CAPTURE=1` 将相机读取和预处理并入推理线程，可与默认预取线程对比。`EKF_TIMING_CSV=/tmp/timing.csv` 输出分阶段耗时，其中 `capture_wait` 单独统计 SDK 等待时间。

## 项目结构

| 目录 | 职责 |
| --- | --- |
| [camera/](camera/README.md)、[io/](io/README.md) | MindVision 采集、串口协议和姿态时间匹配，串口工具可单独构建 |
| [tradition/](tradition/)、[observation/](observation/) | 传统灯条检测、网络推理与解码、角点精修、分类、PnP 和跟踪坐标转换 |
| [src/](src/)、[include/](include/) | [主程序](src/main.cpp)、数据关联、轨迹管理、瞄准参考、控制调度、录像与回放及公共接口 |
| [yaml/](yaml/)、[models/](models/)、[tests/](tests/) | 运行配置、模型和离线测试 |

感谢同济大学 sp_25 视觉方案开源，感谢上海科技大学视觉开源。
