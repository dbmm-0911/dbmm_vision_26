# IMCA Vision

独立的实机视觉云台项目。程序从迈德威视工业相机取图，通过共用串口接收云台姿态并发送 MPC 角度指令，视觉链路包含装甲板检测、PnP、关联、机器人状态跟踪、弹道参考和云台 MPC。


## 构建

依赖 CMake 3.18+、C++20、OpenCV（core、imgproc、imgcodecs、highgui、dnn、calib3d）、Eigen 3.4、PangoCairo、线程库和 MindVision SDK。

```sh
cmake -S . -B build -DMVSDK_ROOT=/path/to/MindVisionSDK -DCMAKE_BUILD_TYPE=Release \
  -DIMCA_WITH_TENSORRT_RTX=OFF -DIMCA_WITH_OPENVINO=OFF
cmake --build build --target imca_vision -j6
# 以下命令启动实机程序，默认会下发角度指令。
./build/imca_vision yaml/imca_vision.yaml
```

运行时串口和相机设备需要可访问。配置默认使用 `/dev/ttyUSB0`，MPC 跟随启用时同一串口以双向方式打开。使用 `gimbal.enabled: 0` 可只接收反馈。默认后端 `tradition` 使用传统灯条配对检测蓝色装甲板，无需模型。省略 `detector.backend` 时也使用该后端。

## GPU 推理

将 `detector.backend` 改为 `cuda`，使用 TensorRT RTX 和 CUDA Runtime 加载 `models/armor_yolo11n_pose_960_fp16_rtx.engine`，无需 OpenCV DNN CUDA。构建时需要 CUDA Toolkit 和 TensorRT RTX SDK。配置时添加 `-DIMCA_WITH_TENSORRT_RTX=ON -DTENSORRT_RTX_ROOT=/path/to/TensorRT-RTX`，必要时用 `-DCUDAToolkit_ROOT=/usr/local/cuda` 指定 CUDA。引擎的精度由构建引擎时的设置决定。

离线测试使用与主程序相同的检测器和配置，生成随机图像，预热 5 帧后统计 50 帧前向耗时。测试不打开相机或串口，不评估检测精度。OpenCV DNN 仅用于图像预处理和非极大值抑制。

## OpenVINO CPU 推理

可同时编译三个后端。以下命令在已有构建目录中加入 OpenVINO。若只使用 CPU，在配置时同时设置 `-DIMCA_WITH_TENSORRT_RTX=OFF`。全新构建还需指定上面的 `MVSDK_ROOT`。

```sh
cmake -S . -B build -DIMCA_WITH_OPENVINO=ON \
  -DOpenVINO_DIR="$HOME/.local/opt/imca-openvino/openvino/cmake"
cmake --build build --target imca_vision openvino_inference_test -j6
```

将 `OpenVINO_DIR` 指向含 `OpenVINOConfig.cmake` 的目录。在 YAML 中用 `detector.backend` 选择后端，停用的后端不读取模型路径。`cuda` 使用 `cuda_engine_path`，`openvino` 使用 `model_path`。选择 OpenVINO 后可执行 `./build/openvino_inference_test yaml/imca_vision.yaml`。原来的 `cpu` 选项和 `cuda_fp16` 开关已移除。

| OpenVINO 模型（相对 YAML 文件） | input_width × input_height |
| --- | --- |
| `../models/armor_yolo11n_pose_960_fp16.onnx` | 960 × 960 |
| `../models/armor_yolo11n_pose_640_ov_fp32.xml` | 640 × 640 |
| `../models/armor_yolo11n_pose_640_ov_int8.xml` | 640 × 640 |

IR 格式的 XML 和同名 BIN 文件需要放在同一目录。

## 离线回归测试

在已配置好 SDK 的构建目录中执行以下命令。测试覆盖帧记录、检测解码、灯条识别、畸变投影、PnP、跟踪切换和伪串口收发，无需打开真实设备。GPU 推理测试独立运行。

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j6
ctest --test-dir build --output-on-failure
```

## 视觉观测模块

[observation/](observation/) 集中管理图像推理、灯条精修和三维观测。相机驱动与串口采集分别留在 `camera/` 和 `io/`，跟踪更新与控制调度留在 `src/`。

| 文件 | 职责 |
| --- | --- |
| [frame_pipeline.hpp](observation/frame_pipeline.hpp) | 同一帧的图像、姿态、预处理和推理结果交接 |
| [armor_pose_detector.cpp](observation/armor_pose_detector.cpp)、[armor_pose_decode.cpp](observation/armor_pose_decode.cpp) | TensorRT RTX 与 OpenVINO 推理、候选解码 |
| [light_bar_detection.cpp](observation/light_bar_detection.cpp)、[light_bar_refinement.cpp](observation/light_bar_refinement.cpp) | 灯条配对与角点精修 |
| [pnp_solver.cpp](observation/pnp_solver.cpp) | 畸变投影、PnP 位姿解算和质量校验 |
| [observation_frame.cpp](observation/observation_frame.cpp) | 预测先验匹配、相机外参和跟踪坐标转换 |
| [observation_pipeline.cpp](observation/observation_pipeline.cpp) | 从检测结果生成本帧的三维观测、轮廓和可选录像数据 |

推理完成后调用 `ObservationPipeline::process`。该接口原地精修检测框，仅读取跟踪器状态。调用方复用 `ObservationResult` 缓冲，先消费本帧观测再处理下一帧。同步模式下缺少姿态时不产生三维观测。重置跟踪参考坐标原点时调用 `reset()`。

## 数据流

```text
迈德威视相机 → BGR 帧 ─┐
                       ├→ 检测 → PnP → 关联与跟踪 → MPC → 串口角度指令
串口姿态 → 按采集时间对齐 ┘
```

串口协议、缓冲和时间匹配见 [io/README.md](io/README.md)。相机 SDK 和设备说明见 [camera/README.md](camera/README.md)。

主要参数位于 [yaml/imca_vision.yaml](yaml/imca_vision.yaml)：

- `camera_input` 配置图像尺寸、轮询和串口收发缓冲。
- `detector`、`light_bar`、`pnp` 配置目标检测与位姿解算。
- `camera`、`tracker`、`association` 配置坐标外参、滤波和数据关联。
- `gimbal` 配置控制周期、MPC 和执行机构模型。串口协议只下发角度指令。

`io/` 目录可单独构建串口接收与发送工具。根目录的 `imca_vision` 是完整相机视觉控制程序。

### 云台控制与离线计时

默认运动学 MPC 每 1 ms 调度一次，预测 40 步，每步 10 ms。首次跟踪和超时重捕获时从反馈初始化，连续跟踪时从上一条指令的角度和速度沿首段加速度推进 1 ms。下位机负责角度闭环。静止目标、反馈与指令均已接近且轴速很低时保持角度，运动期间保留小于 0.09° 的增量。

Yaw ±90° 和 Pitch ±40° 使用串口的固定零位。当前相机适配层将底座姿态设为单位旋转，要求 IMU 零位与机械中位一致。底座独立旋转时需要额外的基座姿态或关节反馈。475°/s 与两轴加速度是规划约束，实际能力需实测。

启用 `BUILD_TESTING` 后可运行两个 5 秒离线场景。每 10 ms 发布一次合成目标，姿态固定，使用实际参考生成与控制调度线程，发送回调只记录时间。测试不打开设备。

```bash
for mode in smooth step; do
    IMCA_CONTROL_BENCH=$mode EKF_CONTROL_CSV=build/$mode.csv \
        build/control_scheduler_test yaml/imca_vision.yaml
done
```

`smooth` 模拟横向往复，`step` 每 500 ms 在 ±1.35 rad 间切换。CSV 中 `sent_ns - control_unix_ns` 是进入调度后到模拟发送完成的时间，另加 `lateness_s` 可计入唤醒延迟。`skipped_ticks` 为累计跳过周期数。

无窗口运行：`./build/imca_vision [config.yaml] --headless`。此模式不创建窗口，使用 SIGINT/SIGTERM 退出。
PnP/EKF 在独立工作线程运行，GUI 主线程消费最新渲染图像；显示限频仍由 `max_refresh_hz` 控制。
设置 `EKF_RECORD_DIR` 开启异步逐帧录像，最多缓存 8 帧，过载时丢弃最旧待录帧，正常退出时排空队列。

第三阶段调优开关（默认沿用系统调度）：
- `EKF_CONTROL_CPU=2` 将控制线程绑定到指定逻辑 CPU；同样支持 `TRACKING`、`INFERENCE`、`CAPTURE`、`RECORDING` 角色。
- `EKF_CONTROL_FIFO_PRIORITY=20` 显式请求 FIFO 实时优先级；需要系统授予相应权限，失败会打印原因并继续运行。
- `EKF_INLINE_CAPTURE=1` 将相机读取和预处理并入推理线程，用于与默认预取线程进行 A/B 对比。
- `EKF_TIMING_CSV=/tmp/timing.csv` 中的 `capture_wait` 单独统计 SDK 等待时间。结合 inference、pipeline_queue 和 capture_to_tracking 的 p95 决定采集线程模式。
CUDA 后端已复用 pinned host/device 缓冲和非阻塞 stream；继续保留完成同步，确保 CPU 解码读取到完整结果。

预览 CSV 和周期截图也由异步录像线程写入。队列统一最多保留 8 个任务，过载时丢弃最旧待执行任务；截图持有独立图像副本。正常关闭等待已保留任务写完，写盘错误在后续入队或显式 finish 时报告。




最后，感谢同济大学sp_25视觉方案开源，感谢上海科技大学视觉开源。
