# EKF 装甲板跟踪

运行 `./build/EKF` 默认启用 Talos 云台 MPC 跟随，使用 `yaml/ekf.yaml`。左侧显示相机画面和 EKF 建模，右侧显示未来 2 秒的 Yaw、Pitch 参考轨迹和 MPC 规划曲线。仿真器需开启外部云台订阅（F5）。火控关闭。

使用 `./build/EKF yaml/ekf_preview.yaml` 可只预览弹道和 MPC 曲线。预览模式下将 `display.show_gimbal_mpc` 设为 `0` 可只显示弹道参考。使用 `./build/EKF yaml/ekf_only.yaml` 可单独观察 EKF。这两种模式均不输出云台指令。

## 两秒弹道参考预览

`runtime.stage: "reference_preview"` 使用当前帧时间作为零点，每 50 ms 计算一次假设发射时的参考角，包含第 2 秒共 41 点。通常沿用 EKF 恒加速度外推，在预计命中时刻评估四块装甲板。默认初速 25 m/s，重力 9.81 m/s²，忽略空气阻力。远端预测对加速度估计误差较敏感。

原地旋转判定只使用关联成功的底盘中心观测。中心在固定锚点 4.5 cm 内持续 0.4 秒后进入稳定状态，偏离超过 12 cm 或观测中断超过 0.2 秒时重新判定。稳定且偏航角速度绝对值达到 0.35 rad/s 时，面板显示 Stationary spin。此时仅在预测副本中把平移速度、加速度及对应协方差行列投影为零，保持当前中心和旋转预测。在线关联仍使用自由运动模型。阈值取自平地旋转记录，缓慢平移可能在退出判定前被当作原地旋转。

金色为连续展开的 Yaw，青色为向上为正的 Pitch，单位为度。紫色虚线标记切板，Plate 为槽位编号（0–3），TOF 为当前解的飞行时间。缺少枪口位姿时标明光心近似。无解处断线，观测超过 200 ms 未更新时清空参考。显示上限 30 Hz，绿色 MPC 曲线从当前反馈角度和角速度出发，按 40 步 × 50 ms 拟合弹道角度。限制取自 gimbal 的角速度、角加速度和俯仰范围，权重沿用角度 MPC。切板处参考角速度置零。参考点缺失或求解失败时隐藏拟合线。该曲线仅为规划预览，不模拟电机延迟，也不发送指令。

启用 `EKF_RECORD_DIR` 后，预览模式额外保存逐刷新采样表 `preview.csv` 和每 150 次刷新一张的窗口合成图。时间戳为纳秒，角度为弧度，飞行时间为秒，残差为米。mpc 列记录拟合角度、角速度（rad/s）、耗时（ms）及收敛标记。空值表示对应点无解。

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
| `include/motion_mpc.hpp`、`src/motion_mpc_impl.hpp` | 三维平台与云台共用的约束 MPC 求解器 |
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

默认配置将 `tracker.yaw_rate_stddev` 设为 [8, 3]，启动时偏航角速度均值仍为零，允许高速旋转目标通过首次更新建立速度估计。角速度绝对值持续 100 ms 超过 `tracker.divergence_yaw_rate_radps`（默认 12 rad/s）或达到 1.5 倍时触发重置。单帧最多累计 50 ms。

为防止偶发错配一直刷新超时计时器，另行累计底盘附近有观测却关联失败的时间。附近范围为较大板半径加 18 cm，匹配成功时以三倍帧间隔扣减，无附近观测时按帧间隔扣减。累计达到 200 ms 时清空旧状态及预览。下一有效帧从无先验的 PnP 重新初始化。帧日志用 reset_yaw_rate、reset_association 或 reset_nonfinite 标注原因。

超过 `runtime.track_timeout_seconds` 没有成功更新后，滤波器会重置并等待新观测初始化。图像叠加使用该帧时刻的状态及同步相机变换；云台控制通过独立周期线程查询当前及未来状态。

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

## Talos 云台 MPC 跟随

无参数启动或显式使用 `yaml/ekf_follow.yaml` 均启用 Talos 云台跟随。只有 `runtime.stage: "mpc_follow"` 与 `gimbal.enabled: 1` 同时成立才会输出角度。此配置使用同步相机反馈、装甲板弹道参考和 40 步角度 MPC，控制周期 50 ms，原地旋转时沿用预览的固定中心判断。默认跟随和预览模式均不发送发射请求。

```bash
cmake --build build -j
# 先启动 Talos/Daedalus 仿真器，并保持第一人称机器人相机视角。
./build/EKF yaml/ekf_follow.yaml
```

跟随配置把偏航过程噪声密度提高到 50，以跟上启停和变速。跟随时根据收到图像时的帧龄将采集时间换算到本机单调时钟，用于预测、反馈差分和 200 ms 过期检查。IPC 和诊断记录保留 UTC 时间。系统时间发生跳变时，跨越跳变且时间异常的旧帧会被跳过。持续没有新鲜观测时仍会解除跟随。

仅跟随模式允许局部弹道无解。远期缺解时，MPC 采用已有的连续有效参考，剩余时段保持最后的有效角度并将参考角速度设为零。首步无解时改为跟随当前 EKF 预测的底盘中心视线。控制日志分别标为 `Tracking solved prefix / tail held` 和 `Tracking center / no ballistic reference`，补齐段不作为弹道样本记录。

在当前仿真器中按 **F5** 开启外部云台命令订阅。启动前停止其他云台命令写端：Talos 三缓冲命令通道采用单生产者、单消费者协议。`camera.use_synchronized_pose` 必须为 `1`；配置加载时会检查这一条件。

每帧从同步相机旋转读取当前视线角度，按帧时间戳差分、低通滤波得到显示用的角速度；底座平移速度单独由云台轴心位置估计，相机因安装杆臂随云台转动的位移不会作为底座平移外推。默认每 50 ms 更新一次未来 2 秒的装甲板弹道参考。降级到中心视线跟随时，角度换算如下。

```text
r = target_position - camera_position
yaw   = atan2(ry, rx)
pitch = atan2(rz, hypot(rx, ry))  # 内部向上为正
```

角速度使用上述函数对相对位置、速度的解析导数。未来光心位置按当前平移速度外推，yaw 沿相邻参考点连续展开，避免跨 ±180° 时绕远路。目标预测包含图像到当前时刻的延迟，以及可配置的 `command_delay_seconds`。云台 MPC 同时惩罚视线角度误差、角速度误差和角加速度，默认 yaw/pitch 规划角速度分别限制为 3/2 rad/s，角加速度为 120/80 rad/s²，并加入俯仰位置约束。

`GimbalFollower` 连续维护已经规划的角度指令状态。首次/跟随重启时从实际角度静止起步，此后按真实发送间隔沿既有轨迹推进，再用新的目标预测更新未来轨迹。实际姿态的延迟角速度不会用来重设指令速度，控制线程将反馈传播到控制时刻，但持续指令初值仍沿原指令轨迹推进。Talos 内部 PID 闭合实际角度反馈环。

输出直接使用这条连续轨迹的绝对角度，已删除依赖内层增益的逆伺服补偿。旧配置中的非零 `servo_time_constant` 会被拒绝，需删除该字段。原补偿按 Kp=12/10 假设，而本机模拟器配置实际为 Kp=50/50；增益不匹配和约 67 ms 反馈延迟可使静止目标也产生大幅振荡。

角度、角速度、角加速度约束作用于规划的指令轨迹，实际执行动态仍取决于内层 PID。俯仰范围以跟踪坐标系中的绝对视线角表示；底盘倾斜时，仿真器自身的本地机械限位仍生效。反馈短暂越过规划俯仰范围时，重新启动的指令会从范围内起步。

命令写入 Talos v2 元数据中偏移 1536 的 `gimbal_cmd` 三缓冲。yaw 转为度，内部向上为正的 pitch 取负后转为度，以匹配当前 Rust 接收端的约定。`fire_advice` 默认不触发；只有开启火控且获得新鲜、明确授权的仿真器遥测时才可能为 `1`，详见后文仿真火控。有效目标观测、反馈或图像延迟超过默认 0.2 秒，或者目标/姿态无效时，发送 `distance_m=-1` 解除跟随。正常退出、关闭窗口和 SIGINT/SIGTERM 也会发送停止命令。

跟随面板中，金色曲线为控制器的参考角度，青色为云台未来规划角度；面板中的 `Next LOS error` 比较当前反馈与第一个未来参考，因此包含这一步的目标运动。独立演示中的 `Angular error / truth` 则比较同一时刻的实际视线与目标真值，单位为度。

无需启动 Talos 即可运行云台闭环演示；该演示固定云台位置，使用带噪三维观测、EKF、MPC，以及与当前本机 Talos 配置同形式、Kp=50、Ki=0、Kd=0.1 的内层 PID：

```bash
./build/gimbal_motion_demo
./build/gimbal_motion_demo --snapshot gimbal_motion_preview.png
ctest --test-dir build --output-on-failure
```

空格暂停，R 重置，Esc/Q 退出。固定种子测试检查 400 个控制周期的收敛及跟随误差。`gimbal_closed_loop_test` 额外覆盖实际 Kp=50/50 和 Rust 默认 Kp=12/10 两套内环参数，0/67/100/150 ms 反馈延迟、静止目标、小幅运动、底座平移、相机杆臂、测量噪声和不规则命令间隔，防止无延迟演示通过而真实闭环振荡。其他测试覆盖解析角速度、yaw 跨界、俯仰制动限位、有限迭代可行轨迹、跟随重启，以及 Talos 命令布局、符号与三缓冲交换。

## 三维运动 MPC 模型预测

设置 `gimbal.enabled: 0`、`display.show_xyz_mpc: 1`，主程序在相机画面右侧显示三维轨迹、XYZ 位置、三维欧氏误差及 Z 高度历史。金色为 EKF 未来轨迹，青色为虚拟平台及其 MPC 计划，灰褐色为 EKF 中心历史。采用等比例轴测投影，三个轴使用相同的米/像素比例。设为 `0` 可关闭。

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

## P0 同帧记录与回放

参见 [P0 实现、记录/回放命令与验收边界](analysis/2026-12-15/P0.md)。构建目标 `p0_replay` 可离线验证真实模型几何、重跑视觉流水线，或按帧键联接实时 EKF 记录。记录模式通过 `EKF_RECORD_DIR` 启用。

## P1 时间与调度

云台控制使用独立周期线程，视觉线程发布目标快照。支持绝对时间预测、总观测年龄判定、发送前过期检查及独立控制日志。默认周期仍为 50 ms，参见 [P1 实现与验证](analysis/2026-12-15/P1.md)。

## 中间参考层与执行机构 MPC

主控制线程已接入未来装甲板选择、重力弹道拦截与 yaw/pitch 参考，再由含输入延迟的角度执行机构模型 MPC 跟随。参数、时间语义、记录回放、闭环曲线和待辨识边界见 [实现与验证](analysis/2026-12-15/P2-reference-mpc.md)。

实际 Bevy/Talos 验证已完成：439 条命令均有接收/应用证据，虚拟目标驱动的真实云台静态/移动 RMSE 约 0.028°/0.126°；默认视觉链路仍未检出目标。数据、复现命令、仅元数据记录和后续问题见 [实际仿真验证](analysis/2026-12-15/P2-live.md)。

## 真实视觉与仿真火控

仅 `yaml/ekf_sim_fire.yaml` 使用 `runtime.stage: "sim_fire"`。此模式要求仿真器授权、同步相机与执行机构遥测、装甲板弹道解和火控配置。普通跟随配置仍关闭火控。仿真器的授权标志由启动环境决定，F5 只切换外部指令订阅。仿真器在发布图像时同步提交遥测，没有图像消费者时，共享内存里的遥测可能停留在上一帧。

火控记录中，同一槽位连续处于 `settling`、`ready`、`cooldown` 的区间为对准窗口。其中 `ready`、`cooldown` 构成通过稳定判定的窗口。冷却期间仍满足姿态与误差要求，发射请求只发生在 `ready`。窗口受控制采样周期和统计起止时间限制。


已跑通真实 RGB 候选、PnP/EKF、枪口/机械限位映射、关节空间 MPC 和受条件约束的仿真发射。最新平地慢转复测为 **43 次请求、43 次发射、43 次装甲命中**，其中旋转阶段 4 次。神经网络域适配尚未完成，当前有明确标记来源的 RGB 几何候选补充。

使用 `tools/run_simulator.sh` 启动普通地图，默认允许模拟火控。普通场景可在 `config.toml` 顶层设置 `talos_allow_fire = false`，也可用 `TALOS_ALLOW_FIRE=0` 临时关闭。复现使用 `tools/run_sim_validation.sh` 和 `./build/EKF yaml/ekf_sim_fire.yaml`，先手动对准并按 F5。条件不满足时不发射；未授权的旧接口不会输出开火建议。配置、日志、测试和边界见 [视觉闭环与仿真火控报告](analysis/2026-12-16/P3-vision-fire.md)。

## 旋转换面与机动跟踪验证

当前已修复平面 PnP 分支锁定、关联协方差不一致，以及斜视灯条细线/断裂漏检。采用 `yaml/ekf_sim_tracking.yaml`（火控关闭）完成真实 RGB 仿真：0.4 与 3 rad/s 纯旋转均零重置、零超时停控；较长往返平移零重置，但仍有约 311 ms 的关联中断，尚未通过完整连续性验收。

运行 `python tools/run_tracking_validation.py slow --output build/tracking-slow` 可复测，另有 `fast`、`translation --hold-seconds 4` 场景。实际速度、误差、失败记录与完整复现步骤见 [旋转换面与机动测试报告](analysis/2026-12-16/P4-tracking.md)。P3 的火控命中率是历史结果，本次跟踪改动尚未重新验收火控。
