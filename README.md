# EKF 装甲板跟踪

本项目从 Talos 仿真器读取相机图像和同步位姿，使用 YOLO11 姿态模型检测装甲板并估计其三维位置，再通过扩展卡尔曼滤波（EKF）持续跟踪机器人底盘及其四块装甲板。默认使用 yaw/pitch MPC 驱动仿真器云台，使视线跟随目标底盘中心。程序以 C++20、Eigen、OpenCV 实现，显示实时检测、预测及云台控制结果。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `src/main.cpp` | 启动、逐帧流水线、跟踪生命周期、显示和耗时统计 |
| `src/simulator_frame_reader.cpp` | 映射仿真器共享内存，读取图像并匹配同帧位姿 |
| `src/armor_pose_detector.cpp` | YOLO11 姿态模型预处理、推理、解码和 NMS |
| `src/light_bar_refinement.cpp` | 利用 HSV 灯条区域精修四角点 |
| `src/pnp_solver.cpp` | 从图像角点解算装甲板 PnP 位姿并过滤劣质解 |
| `src/observation_frame.cpp` | 将相机光学坐标系下的结果转换到跟踪坐标系 |
| `src/plate_association.cpp` | 将每帧检测匹配到四个预测槽位 |
| `src/robot_tracker.cpp` | 机器人运动状态的 EKF 初始化、预测和更新 |
| `src/stationary_detector.cpp` | 同槽位原始观测的静止检测；实验分支中融合软零速/零加速度约束 |
| `include/motion_mpc.hpp`、`src/motion_mpc_impl.hpp` | 二维、三维共用的约束 MPC 求解器 |
| `src/xyz_simulation.cpp` | 三维平台滚动预测、时间重采样和轨迹面板 |
| `src/gimbal_mpc.cpp`、`src/gimbal_view.cpp` | 三维视线到角度参考、云台反馈、角度 MPC 与面板 |
| `include/detail/simulator_protocol.hpp` | Talos v2 共享内存布局与云台命令结构 |
| `examples/gimbal_motion_demo.cpp` | 三维随机目标、EKF、云台 MPC 与 Talos 形式的内层 PID 闭环演示 |
| `examples/xyz_motion_demo.cpp` | 独立三维随机运动、带噪观测、EKF 与 MPC 闭环演示 |
| `src/model_view.cpp` | 将观测和预测板投影并绘制到图像 |
| `src/app_config.cpp`、`yaml/ekf.yaml` | 读取并校验 YAML 配置；路径相对于配置文件所在目录 |
| `include/` | 模块接口和数据结构 |

## 数据流

```mermaid
flowchart LR
    A[Talos 共享内存\n图像 + 同步位姿] --> B[取最新帧\nRGB 转 BGR]
    B --> C[Letterbox + Blob]
    C --> D[YOLO11 姿态推理\n框 + 4 角点 + 置信度]
    D --> E[NMS]
    E --> F[HSV 灯条角点精修]
    F --> G[PnP\n相机坐标系位姿]
    G --> H[相机外参变换\n统一跟踪坐标系]
    H --> I[装甲板观测]
    I --> J{EKF 已初始化?}
    J -- 否 --> K[选择种子观测并初始化]
    J -- 是 --> L[按仿真时间戳预测]
    K --> M[板位关联]
    L --> M
    M --> N[联合 EKF 更新]
    N --> O[显示观测、预测和状态]
    N --> P[未来 XYZ 位置和速度]
    P --> Q[未来 yaw/pitch 及角速度]
    Q --> R[角度 MPC + 实际姿态反馈]
    R --> S[Talos 云台命令]
```

默认 `runtime.frame_pipeline: 1`：后台线程取帧并为下一帧预处理，推理/解码和当前帧的精修、位姿估计、跟踪、显示交错运行；推理网络由推理线程独占。待处理帧缓冲保留较新的帧，因此在处理速度跟不上仿真时可能跳帧。设为 `0` 可使用串行路径便于比较。滤波的 `dt` 由仿真帧时间戳计算，而非处理耗时；重复或倒退的序号/时间戳会被跳过。

## 实现思路

### 1. 读取图像与同步位姿

`SimulatorFrameReader` 以只读/读写文件映射方式连接配置中的元数据区和图像池，校验 Talos IPC 头部及图像尺寸。图像和四路位姿通过三缓冲区状态字交换；位姿可能先于图像发布，读取器会缓存位姿，仅把序号和纳秒时间戳都与图像吻合的记录交给当前帧。图像池数据是 RGB，读取后转换为 OpenCV 常用的 BGR。

### 2. 检测和角点精修

输入图像按比例缩放并补边到模型输入尺寸，模型输出候选框、目标分数以及四个关键点的坐标和分数。解码阶段把坐标还原到原图，再按置信度阈值和 NMS 阈值筛选。关键点顺序固定为**左上、左下、右下、右上**。

灯条精修以模型角点为初值，在局部 HSV 前景中用轮廓和 PCA 拟合灯条轴线，再沿轴线统计像素占比并插值端点。搜索区域受轮廓尺寸、方向、偏移等几何条件约束；扩展搜索只在初次候选碰到搜索边界时触发。精修结果还需通过凸性、面积、间距、长度和位移比例检查，未通过时保留模型原角点。

### 3. PnP 和坐标变换

PnP 把已知宽高的平面矩形与四个图像角点对应，使用相机内参、畸变系数和 `solvePnP` 求装甲板旋转及平移。程序拒绝关键点分数不足、四边形退化/非凸、目标在相机后方或加权重投影误差过大的解。平移单位为米。

PnP 输出位于相机光学坐标系，约定 `+X` 向右、`+Y` 向下、`+Z` 向前，装甲板正面法向为局部 `-Z`。`camera.use_synchronized_pose: 1` 时，读取同帧仿真器位姿，把相机位置和姿态变换到跟踪坐标系；跟踪原点取首个有效帧的云台轴心。设为 `0` 时使用固定相机外参，仅适合相机不动的回放。缺少同步位姿时，该帧仍可运行图像检测，但不生成跟踪观测。

### 4. 关联与 EKF

跟踪器用 17 维状态描述机器人：底盘三维位置、线速度、线加速度、偏航及其角速度/角加速度、两组装甲板的半径差和高度差，以及底盘 pitch/roll。四个槽位具有固定组别、方位角和安装俯仰角。

首次初始化时，优先选择有完整旋转信息且质量较好的观测，并按 `tracker.initial_slot` 先验反推底盘姿态和中心。之后每帧先按时间间隔进行恒加速度预测，并为平移和偏航加入 jerk 连续白噪声模型。

关联先依据板的可见性、法向方位角门限和位置马氏距离筛掉不可能的匹配，再用匈牙利算法求一对一低代价分配。整组匹配还要通过按联合观测维数选择的卡方门限；只有一个候选时，若它无法以足够似然区分不同槽位，则放弃该次匹配。有效匹配共享同一个状态先验，堆叠位置及可用的旋转创新进行联合 EKF 更新。协方差用 Joseph 形式更新并对称化，以改善数值稳定性。

超过 `runtime.track_timeout_seconds` 没有成功更新后，滤波器会重置并等待新观测初始化。显示预测时会按从帧接收到绘制开始的延迟将当前状态向前外推。

## 关键知识点

- **坐标系和角点顺序必须一致**：模型/PnP 的角点顺序、PnP 物体坐标、法向方向、相机外参及槽位安装角共同决定姿态符号。调整相机方向或车体模型时，应整体核验，不要单独猜测某一个角度参数。
- **单位**：图像与重投影误差为像素；位置、板尺寸、半径为米；YAML 中 `*_deg` 为度；内部角度为弧度；时间戳为纳秒，过程模型使用秒。
- **标准差与方差**：名称为 `*_stddev` 的配置填写标准差，程序在协方差中平方。过程噪声密度（如 jerk density、tilt noise density）不是标准差，不应平方后再填。
- **马氏距离门控**：按预测不确定度归一化的位置残差。较小卡方门限意味着更严格地拒绝离群观测；较大的测量噪声会扩大预测协方差并降低观测权重。
- **观测质量链条**：检测分数和角点分数影响筛选；PnP 重投影误差过滤几何不一致的角点；位置和旋转观测噪声决定 EKF 对通过筛选观测的信任程度。这些环节作用不同，调参时应按症状定位。
- **处理速率和显示速率分离**：`display.max_refresh_hz` 限制窗口刷新，不会降低逐帧检测/跟踪频率；`runtime.pipeline_max_fps` 才限制流水线推理频率。0 表示不限速。

## 构建与运行

### 依赖

- CMake 3.16 或更高版本
- 支持 C++20 的编译器
- Eigen 3.4 或更高版本（Ubuntu 可用 `sudo apt install libeigen3-dev` 安装）
- OpenCV（`core`、`imgproc`、`imgcodecs`、`highgui`、`dnn`、`calib3d`）
- `pkg-config` 和 PangoCairo（`pangocairo`）
- pthread/平台线程库
- Talos 仿真器及可访问的 IPC 文件

默认检测后端为 CUDA，因此运行环境中的 OpenCV DNN 需带 CUDA 支持。CPU 可使用 OpenCV CPU 后端；可选 OpenVINO 后端需要安装 OpenVINO 开发库并启用构建选项。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/EKF                 # 使用 yaml/ekf.yaml
./build/EKF path/to/ekf.yaml
```

可选构建选项：

```bash
cmake -S . -B build-openvino -DCMAKE_BUILD_TYPE=Release -DEKF_WITH_OPENVINO=ON
cmake --build build-openvino -j
```

使用 TensorRT RTX 时，还需安装 CUDA Toolkit 和 TensorRT RTX SDK，并传入 SDK 路径：

```bash
cmake -S . -B build-trt -DCMAKE_BUILD_TYPE=Release \
  -DEKF_WITH_TENSORRT_RTX=ON -DEKF_TENSORRT_RTX_ROOT=/path/to/tensorrt-rtx
cmake --build build-trt -j
```

CUDA/TensorRT 引擎须与模型输入输出形状相符；更换 ONNX 模型后应重新生成 TensorRT RTX 引擎。配置文件中的模型、IPC 路径均按 YAML 文件位置解析。

程序接受至多一个 YAML 参数，启动时会执行模型预热。按 `Esc` 关闭窗口。

## 参数调整指南

主要配置在 [yaml/ekf.yaml](yaml/ekf.yaml)，加载时会进行范围和几何校验。建议一次只调整一类参数，并记录同一段回放中的有效观测数、关联数、重投影误差、延迟和轨迹稳定性。

| 现象 / 目标 | 调整项 | 调整方向与影响 |
| --- | --- | --- |
| 检测漏掉较暗/较小目标 | `detector.confidence_threshold` | 适当降低可保留较弱候选，也会增加误检和后续计算。 |
| 同一装甲板出现重复框 | `detector.nms_threshold` | 适当降低通常会更积极地抑制重叠框；也可能压掉相邻目标。 |
| HSV 灯条精修经常失败 | `light_bar.hsv_min/max`、`min_core_occupancy`、`min_endpoint_occupancy` | 先检查 HSV 前景是否覆盖灯条，再放宽占比筛选。精修失败会回退到模型角点。 |
| PnP 解不稳定或观测被拒 | `camera.camera_matrix`、`camera.distortion`、`pnp.width_m/height_m` | 优先校准相机内参/畸变并核实板实际尺寸；只有确知检测噪声后再调整 `max_reprojection_error_px`。放宽门限会接纳更差的几何解。 |
| 相机移动时观测坐标跳变/缺失 | `camera.use_synchronized_pose` 及同帧 IPC 位姿 | 移动相机应使用同步位姿；检查轴心、云台、相机位姿是否与图像序号和时间戳匹配。固定外参模式只适合静止相机。 |
| 首次初始化偏到错误板槽 | `tracker.initial_slot`、`slot_groups`、`slot_azimuth_deg`、`slot_mount_pitch_deg` | 按场景中第一块可靠观测对应的槽位和实际车体安装布局配置；错误槽位先验会导致整体姿态偏置。 |
| 预测轨迹抖动，观测正常 | `tracker.measurement_stddev`、`orientation_stddev` | 适当增大对应观测噪声标准差会降低单帧观测的权重、让轨迹更平滑，但会增加跟随滞后。 |
| 快速运动时预测跟不上 | `translation_jerk_density`、`yaw_jerk_density` | 适当增大过程噪声密度，使滤波器更快响应加速度变化；过大时轨迹更容易抖动。 |
| 长时间无检测时预测漂移大 | 过程噪声密度、`runtime.track_timeout_seconds` | 减小噪声可降低短期外推漂移；适当缩短超时可更快清除失效轨迹。超时后会重新初始化。 |
| 误匹配到相邻板/离群检测进入轨迹 | `association.chi_square_limits`、`yaw_gate_deg`、`min_view_cosine` | 减小卡方门限或偏航门限会收紧候选；调整 `min_view_cosine` 可收紧/放宽可见法向约束。门限过紧会丢失真实匹配。 |
| 同帧只剩一个匹配且经常被拒 | `association.min_single_likelihood_ratio` | 降低值会允许较难区分槽位的单板匹配；提高值更保守，避免不确定的槽位更新。 |
| 延迟过高 | `runtime.pipeline_max_fps`、`runtime.frame_pipeline`、`detector.backend`、`detector.input_width/height` | 先查看阶段耗时；可限推理频率、启用流水线、选择适合的后端或减小输入尺寸。输入尺寸变化需与模型/引擎支持的形状一致，精度可能下降。 |
| 窗口刷新占用高 | `display.max_refresh_hz`、`display.single_window` | 降低刷新频率或仅显示合成窗口；检测和跟踪仍逐帧执行。 |

### 定位延迟

默认每 120 帧打印一个阶段耗时摘要（平均值 / p50 / p95 / 最大值），覆盖取帧、颜色转换、预处理、推理、解码、角点精修、PnP、跟踪、渲染和 GUI。设置 `EKF_TIMING_CSV` 可将逐帧数据写入 CSV：

```bash
EKF_TIMING_CSV=/tmp/ekf-timing.csv ./build/EKF
```

先关注 p95：`inference` 高时检查模型、后端或输入尺寸；`keypoint_refine` 高时检查灯条 ROI 与候选数；`pose_estimation` 高时看每帧检测数量；`rendering`/`display` 高时降低刷新率或窗口数量。流水线模式下 `pipeline_queue`、`result_queue` 和 `preprocess_overlap` 用于观察线程排队与重叠情况。

## 配置分区速查

- `simulator`：IPC 路径、图像尺寸和取帧轮询间隔。
- `detector`：模型、后端、输入尺寸、置信度/NMS、CUDA 精度和可选 TensorRT RTX 引擎。
- `light_bar`：HSV 阈值、局部搜索范围、灯条几何和端点占比约束。
- `pnp` / `camera`：装甲板尺寸、PnP 质量门限、相机内参、畸变和外参模式。
- `tracker`：四槽几何、初始槽位、状态先验、测量噪声与过程噪声。
- `association`：门控阈值、可见性约束和未匹配代价。
- `gimbal`：云台控制开关、预测域、角速度/角加速度约束、俯仰范围、延迟和反馈参数。
- `display`：颜色、绘图样式、窗口数量及刷新上限。
- `runtime`：流水线、推理限频、帧超时和跟踪超时。

## 静止检测与零运动约束实验

当前分支 `experiment/stationary-zupt` 在独立工作区进行 A/B 测试。`tracker.stationary.enabled: 1` 启用原始世界坐标窗口静止检测，以及 20 Hz 的软零速度、零加速度观测；设为 `0` 恢复同一代码中的基线行为。原有过程噪声和真实观测噪声保持一致。

```bash
cmake --build build --target stationary_ab stationary_detector_test -j4
./build/stationary_ab --seeds 10 --first-seed 100 --output experiments/results/stationary_ab
python3 experiments/plot_stationary_ab.py experiments/results/stationary_ab
ctest --test-dir build --output-on-failure
```

对照使用同一组合成 PnP 后观测，覆盖单板/双板、不同噪声、采样抖动、起停、缓慢平移和原地旋转。统计同时报告抖动标准差、相对真值的 RMSE、偏差和约束解除延迟。单板下虽然曲线更平稳，但偏差和起步迟滞可能增大；不能仅凭抖动下降判断定位更准。完整方法、逐帧 CSV 和图见 [实验报告](experiments/results/stationary_ab/REPORT.md)。本次不是 Talos 真实图像实测。

## Talos 云台 MPC 跟随

默认 `gimbal.enabled: 1`。控制对象是仿真器云台的 yaw、pitch，目标为 EKF 估计的底盘中心。主程序侧栏优先显示角度 MPC；设置 `gimbal.enabled: 0` 可关闭命令输出并恢复下方介绍的二维/三维虚拟平台面板。

```bash
cmake --build build -j
# 先启动 Talos/Daedalus 仿真器，并保持第一人称机器人相机视角。
./build/EKF
```

在当前仿真器中按 **F5** 开启外部云台命令订阅。启动前停止其他云台命令写端：Talos 三缓冲命令通道采用单生产者、单消费者协议。`camera.use_synchronized_pose` 必须为 `1`；配置加载时会检查这一条件。

每帧从同步相机旋转读取当前视线角度，按帧时间戳差分、低通滤波得到显示用的角速度；底座平移速度单独由云台轴心位置估计，相机因安装杆臂随云台转动的位移不会作为底座平移外推。每 50 ms 将 EKF 未来 1 秒的三维中心位置、速度转换为视线角度和角速度：

```text
r = target_position - camera_position
yaw   = atan2(ry, rx)
pitch = atan2(rz, hypot(rx, ry))  # 内部向上为正
```

角速度使用上述函数对相对位置、速度的解析导数。未来光心位置按当前平移速度外推，yaw 沿相邻参考点连续展开，避免跨 ±180° 时绕远路。目标预测包含图像到当前时刻的延迟，以及可配置的 `command_delay_seconds`。云台 MPC 同时惩罚视线角度误差、角速度误差和角加速度，默认 yaw/pitch 规划角速度分别限制为 3/2 rad/s，角加速度为 12/8 rad/s²，并加入俯仰位置约束。

`GimbalFollower` 连续维护已经规划的角度指令状态。首次/跟随重启时从实际角度静止起步，此后按真实发送间隔沿既有轨迹推进，再用新的目标预测更新未来轨迹。实际姿态的延迟角速度不会用来重设指令速度，也不对实际角度做速度外推后再加到指令上。Talos 内部 PID 闭合实际角度反馈环。

输出直接使用这条连续轨迹的绝对角度，已删除依赖内层增益的逆伺服补偿。旧配置中的非零 `servo_time_constant` 会被拒绝，需删除该字段。原补偿按 Kp=12/10 假设，而本机模拟器配置实际为 Kp=50/50；增益不匹配和约 67 ms 反馈延迟可使静止目标也产生大幅振荡。

角度、角速度、角加速度约束作用于规划的指令轨迹，实际执行动态仍取决于内层 PID。俯仰范围以跟踪坐标系中的绝对视线角表示；底盘倾斜时，仿真器自身的本地机械限位仍生效。反馈短暂越过规划俯仰范围时，重新启动的指令会从范围内起步。

命令写入 Talos v2 元数据中偏移 1536 的 `gimbal_cmd` 三缓冲。yaw 转为度，内部向上为正的 pitch 取负后转为度，以匹配当前 Rust 接收端的约定。`fire_advice` 始终为 `0`。有效目标观测、反馈或图像延迟超过默认 0.2 秒，或者目标/姿态无效时，发送 `distance_m=-1` 解除跟随。正常退出、关闭窗口和 SIGINT/SIGTERM 也会发送停止命令。

金色曲线为目标未来视线角，青色为云台未来规划角度；面板中的 `Next LOS error` 比较当前反馈与第一个未来参考，因此包含这一步的目标运动。独立演示中的 `Angular error / truth` 则比较同一时刻的实际视线与目标真值，单位为度。

无需启动 Talos 即可运行云台闭环演示；该演示固定云台位置，使用带噪三维观测、EKF、MPC，以及与当前本机 Talos 配置同形式、Kp=50、Ki=0、Kd=0.1 的内层 PID：

```bash
./build/gimbal_motion_demo
./build/gimbal_motion_demo --snapshot gimbal_motion_preview.png
ctest --test-dir build --output-on-failure
```

空格暂停，R 重置，Esc/Q 退出。固定种子测试检查 400 个控制周期的收敛及跟随误差。`gimbal_closed_loop_test` 额外覆盖实际 Kp=50/50 和 Rust 默认 Kp=12/10 两套内环参数，0/67/100/150 ms 反馈延迟、静止目标、小幅运动、底座平移、相机杆臂、测量噪声和不规则命令间隔，防止无延迟演示通过而真实闭环振荡。其他测试覆盖解析角速度、yaw 跨界、俯仰制动限位、有限迭代可行轨迹、跟随重启，以及 Talos 命令布局、符号与三缓冲交换。

## 三维运动 MPC 模型预测

设置 `gimbal.enabled: 0`、`display.show_xyz_mpc: 1`，主程序在相机画面右侧显示三维轨迹、XYZ 位置、三维欧氏误差及 Z 高度历史。金色为 EKF 未来轨迹，青色为虚拟平台及其 MPC 计划，灰褐色为 EKF 中心历史。采用等比例轴测投影，三个轴使用相同的米/像素比例。设为 `0` 可关闭；同时启用二维和三维开关时优先显示三维。

每帧从 `RobotTracker::center(seconds)`、`velocity(seconds)` 读取当前后验及未来 0.05～1.00 秒的 XYZ 位置、速度。三维平台按仿真时间戳以 20 Hz 推进，使用全部 20 个未来状态求解，每次执行首步，再由新观测更新参考。帧率不规则时，将当前帧及其预测序列线性重采样到控制时钟。平台从首次 EKF 中心静止起步；跟踪超时、空闲、非有限数据或采样间隔超过一秒时重置。

三轴均采用离散双积分运动模型，位置、速度和加速度的单位分别是 m、m/s、m/s²：

```text
s = [x, y, z, vx, vy, vz]ᵀ,  u = [ax, ay, az]ᵀ
p[k+1] = p[k] + dt*v[k] + 0.5*dt²*u[k]
v[k+1] = v[k] + dt*u[k]
J = Σ (10*||p[k]-p_ref[k]||² + ||v[k]-v_ref[k]||² + 0.1*||u[k]||²)
```

控制器使用 ADMM 求解，三轴共享一次预分解的系统矩阵。默认每轴限速 2 m/s、限加速度 3 m/s²；这些限制作用于各轴分量，合速度可能超过 2 m/s。`XYZMpcConfig` 可调整预测步数、步长、约束、权重和求解精度。达到迭代上限时 `converged` 为假，返回轨迹仍逐步满足速度及加速度约束。当前平台速度越界、参考长度不符或状态非有限时抛出 `std::invalid_argument`。参考速度可以超过平台限速，平台仍按自身约束求解。

接口见 [xyz_mpc.hpp](include/xyz_mpc.hpp)：

```cpp
#include "xyz_mpc.hpp"

ekf::XYZMpcConfig config;
ekf::XYZMpc controller(config);
ekf::XYZState current{{0, 0, 0}, {0, 0, 0}};
std::vector<ekf::XYZState> reference(config.horizon, {{1, 2, 0.5}, {0, 0, 0}});
auto plan = controller.solve(current, reference);
// reference[0] 对应当前时刻 + dt，plan.predicted 同样从下一步开始。
current = plan.predicted.front();  // 理想仿真中执行首步；下一周期重新求解。
```

独立三维演示无需启动 Talos，包含 XYZ 随机运动、独立位置高斯噪声（每轴标准差 0.08 m）、三轴 EKF 和 MPC。金色为 EKF 预测，青色为平台轨迹及计划，紫色为真值，灰色为观测。空格暂停，R 重置，Esc/Q 退出：

```bash
cmake --build build --target xyz_motion_demo xyz_mpc_demo xyz_mpc_test -j
./build/xyz_motion_demo
./build/xyz_motion_demo --snapshot xyz_motion_preview.png  # 无窗口、固定种子、400 步检查
ctest --test-dir build --output-on-failure
```

`xyz_mpc_demo` 还可以从标准输入读取无表头的 `timestamp_ns x_m y_m z_m`，输出最近十秒的三维轨迹 CSV；可选第一个参数为面板截图路径。该格式不含速度和未来状态，因此以当前输入位置作为定点参考。主程序和随机运动演示则使用完整未来位置与速度序列。

三维 MPC 平台使用理想运动模型，只作预测及显示，不向设备输出控制指令。MPC 平台跟踪误差与 EKF 估计误差含义不同；主程序的参考是 EKF 估计，独立随机运动演示的误差相对于仿真真值计算。

## 独立二维随机运动仿真

```bash
cmake --build build --target xy_motion_demo -j
./build/xy_motion_demo
```

该演示独立运行，不读取相机或设备数据。按空格暂停或继续，按 R 更换随机种子并重置，按 Esc 或 Q 退出。

运动源受非线性阻力、回弹力和随机外力影响。每个周期给 X、Y 真值分别加入独立零均值高斯噪声，默认每轴标准差为 0.08 m，可在 [xy_motion_demo.cpp](examples/xy_motion_demo.cpp) 调整 `sensor_sigma`。观测噪声与运动扰动使用独立的随机数引擎。

独立 EKF 每轴估计位置、速度、外力，只接收带噪位置。首次观测初始化位置，速度和外力初值为零。每 50 ms 从当前后验副本向前预测 20 步，未来随机扰动取零均值。MPC 以 +0.05 至 +1.00 秒的全部 20 组预测位置和速度为参考，只执行第一步，然后用新观测重新计算。

- 紫色曲线为仿真真值，灰色散点为带噪位置，青色曲线为虚拟平台实际路径。历史窗口为 10 秒。
- 金色空心圆为 EKF 当前估计，点线为未来 1 秒预测，菱形为预测终点。
- 右侧青色数值和曲线为虚拟平台与同时刻真值的欧氏距离。金色数值为 EKF 当前估计与同时刻真值的距离。

运行 `./build/xy_motion_demo --snapshot xy_motion_preview.png` 可无窗口运行固定种子的 400 步检查，导出第 8 秒的画面并打印观测、当前估计、平台位置相对真值的二维均方根误差。

## 二维移动平台 MPC

`xy_mpc` 是独立的 C++20 库，接口见 [xy_mpc.hpp](include/xy_mpc.hpp)，闭环示例见 [xy_mpc_demo.cpp](examples/xy_mpc_demo.cpp)。示例用理想双积分模型模拟平台运动，无需启动 Talos。主程序与示例共用 [XYSimulation](src/xy_simulation.cpp)。

设置 `gimbal.enabled: 0`、`display.show_xyz_mpc: 0`、`display.show_xy_mpc: 1` 可使用原二维面板。每帧读取已初始化的 EKF 底盘中心 XY 估计，短时缺测沿用滤波器预测。跟踪超时、进入空闲或样本间隔超过 1 秒时清空历史。未初始化时等待，不生成预设路径。

面板在当前帧时间的基础上，每隔 50 ms 调用一次对应预测时刻的 `center(seconds)`，绘制未来 1 秒共 20 个点。金色空心圈表示当前中心，金色折线延伸至菱形终点，灰褐色细线表示中心历史。预测折线仅用于显示。

青色轨迹表示虚拟平台最近 10 秒的运动。平台从首次估计位置静止起步，每 50 ms 推进一步，按时间戳插值到当前采样点，并将该点作为 MPC 的定点参考。首帧即可显示，无需缓存一秒。下方误差为当前 EKF 中心到虚拟点的距离。虚拟点只用于显示，不代表 Talos 底盘真值，不输出设备控制指令。

独立示例从标准输入读取无表头、空白分隔的 `timestamp_ns x_m y_m` 数据，导出最近 10 秒的轨迹和面板截图。因输入不含 EKF 状态，独立示例只显示历史轨迹。

使用已配置的构建目录运行示例和测试（测试需要 `BUILD_TESTING=ON`）：

```bash
cmake --build build --target xy_mpc_demo xy_mpc_test -j
./build/xy_mpc_demo xy_mpc_preview.png < centers.txt > trajectory.csv
(cd build && ctest -R xy_mpc_test --output-on-failure)
```

每个控制周期向 `XYMpc::solve` 传入平台当前位置、速度和接下来 `horizon` 个采样点的参考位置、速度。第一个参考点对应当前时刻加 `dt`。所有量使用同一平面坐标系，单位为米和秒。定点停车时可用相同的位置和零速度填满参考序列。

默认步长 0.05 秒，预测 20 步。每步假设加速度恒定，按梯形积分更新位置。控制器使用 ADMM 最小化位置误差、速度误差和加速度的加权平方和，默认权重分别为 10、1 和 0.1。每轴速度和加速度的绝对值分别限制为 2 m/s 和 3 m/s²，合速度可能超过 2 m/s。参数通过构造时传入的 `XYMpcConfig` 调整。

`XYPlan::acceleration` 为首步加速度，`predicted` 为未来状态序列。每周期只执行首步，然后用最新平台状态重新求解。若 `converged` 为假，返回的轨迹已按约束逐步修正，但求解未达到指定精度。初始速度越界、输入含非有限数或参考长度错误会抛出 `std::invalid_argument`。
