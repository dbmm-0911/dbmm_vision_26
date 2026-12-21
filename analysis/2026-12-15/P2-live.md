# Bevy/Talos 实际仿真验证

后续视觉补全、机械限位映射与仿真火控结果见 [P3 报告](../2026-12-16/P3-vision-fire.md)。下文保留 P2 阶段的历史验证边界。

**云台参考层到执行机构的实时链路已验证；默认视觉到云台的整链路未通过。** 两项结果分别记录，不以虚拟目标替代视觉检测结果。

2026-12-15 在本机实际运行更新后的 Bevy 仿真器、Talos 共享内存、参考生成器、弹道解算、执行机构 MPC 和仿真器 PID。正式云台实验约在北京时间 22:24:35–22:24:57 进行。实验结束后已停止本次启动的进程并解除控制。

## 云台闭环结果

`gimbal_live_validate` 显式使用虚拟装甲板观测，读取真实仿真同步姿态，经生产 `ControlScheduler → AimReferenceGenerator → ActuatorMpc` 链路发送真实 Talos 命令。没有调用视觉检测器；没有把虚拟目标写入生产 EKF 的视觉输入。工具记录真实枪口/相机方向，渲染端记录命令接收、首次 PID 应用时刻。

前 10 秒为固定虚拟目标，后 12 秒为平滑移动目标，提供完整板姿态观测。目标在初始枪口方向附近约 4 m，yaw 变化项为 `0.06*(1-cos(0.8*t))`，pitch 为 `0.015*(1-cos(0.6*t))`，单位 rad；另外有 0.035 rad 初始 yaw 转移。参考层仍执行选板和重力弹道解算。

| 检查项 | 实测结果 |
| --- | --- |
| 控制 tick / 成功发送 | 441 / 439 |
| 在渲染记录中按发送时间戳找到接收及首次应用 | **439 / 439** |
| 已发送计划收敛 | **439 / 439** |
| 同步姿态样本 | 4730 帧 |
| 订阅状态抽样 | 1095 次，关闭次数 0 |
| 静态参考二维角 RMSE | **0.0278°** |
| 移动参考二维角 RMSE / P95 / 最大值 | **0.1258° / 0.1932° / 0.1994°** |
| 命令发送到首次应用，中位 / P95 | **5.74 ms / 8.03 ms** |
| 反馈来源帧年龄，中位 / P95 | 18.55 ms / 21.39 ms |
| 参考生成，中位 / P95 | 5.23 ms / 6.48 ms |
| MPC 求解，中位 / P95 / 最大 | 0.264 ms / 0.378 ms / 2.123 ms |

角误差比较的是**参考样本对应的未来时刻**与真实同步姿态插值，yaw/pitch 二维误差范数的均方根。静态统计区间为 2–9.5 秒，移动统计从 12 秒起；启动及移动起步段不混入稳态统计。首个等待输入 tick 和结束时被停止请求取消的 tick 各 1 次，不是运行中 QP 失败。

![真实云台跟随参考](p2-live-following.png)

原始证据：

- [统计及正式实验事件](p2-live-summary.json)
- [逐 tick 控制 CSV](p2-live-control.csv)
- [真实同步姿态 CSV](p2-live-feedback.csv)
- [发送、接收、首次应用联接表](p2-live-command-ack.csv)
- [同一参考时刻的真实姿态和误差](p2-live-reference-tracking.csv)

原始渲染元数据包位于仿真器 `build/p2-actuator-final/session-1797344673836346700`，包含本次运行配置、真实场景几何和命令应用记录。它是仅元数据模式，不包含 PNG。

本次没有发射弹丸，因此没有验证弹丸碰撞或命中率。闭环曲线证明真实仿真云台执行了所生成的参考，不能等同于真实目标的视觉跟踪精度或物理弹道命中验证。

## 默认视觉链路结果

单独运行实际渲染图像 → TensorRT RTX CUDA 检测 → 角点精修 → PnP → EKF，使用原 `yaml/ekf.yaml`（检测阈值 0.80），未降低生产阈值。

- 记录 1529 帧，原始检测 0，精修检测 0，跟踪均未初始化。
- 该隔离视觉运行没有产生 MPC 跟随命令，故**视觉端到端验证不通过**。
- 当前视角中有蓝色装甲，但尚未区分模型域差异、目标可见性/尺度、光照、阈值等原因，不能直接归因为某一项。

[视觉统计](p2-live-vision-summary.json)，[失败场景诊断截帧](p2-live-no-detection.png)。完整 EKF 元数据位于 `build/p2-live/ekf-final/ekf-1797344172392314410`。

另一个实际约束问题是安装偏角与机械角范围：原始云台约 ±45° 机械 pitch，当前枪口存在约 25° 固定安装偏角。车体近水平时，枪口实际绝对 pitch 约为 **[-20°,70°]**，不能简单等同于当前规划使用的约 ±45° 世界视线范围。初始对准命令要求约 -24.3°，实际同步反馈停在约 -19.95°。当前出生场景中的高低位置会影响目标是否能被居中瞄准。需要结合车体姿态、安装变换和原始关节限位建立可达域，而非盲改一个世界角常量。

## 此次为验证补齐的实现

1. CMake 未指定构建类型时默认 Release；显式 Debug 和多配置生成器保留。无优化构建的参考生成曾达到约 140–160 ms，与图像处理叠加后被 200 ms 总年龄门限拒绝。没有通过放宽门限掩盖该问题。
2. 增加 `TALOS_RECORD_METADATA_ONLY=1`、`EKF_RECORD_METADATA_ONLY=1`。同步 PNG 写盘曾将取帧延迟推至秒级，不能拿这种受记录负载干扰的数据评价实时跟随。新模式保留同帧元数据及命令应用时间，`image` 为空；原始 PNG 记录默认行为保留。
3. 控制 CSV 补齐命令、反馈、第一步参考的 yaw/pitch、迭代数和收敛状态；JSON 补齐计划命令，便于独立审计。
4. 新增明确标注虚拟输入的 `gimbal_live_validate` 和分析脚本 `tools/analyze_gimbal_live.py`。诊断工具拒绝陈旧首帧，并检查 Talos 订阅状态；旧消费者遗留的未读帧不会绑定本次诊断原点和时间。

退化观测诊断也暴露了参考鲁棒性边界：只给位置/方位先验、未给完整姿态且运动起步速度突变时，出现过约 24° 的参考瞬时跳变，后续移动段 RMSE 约 0.84°。正式表格使用完整姿态和平滑起步；该较弱观测场景不被当作正式平滑测试的精度结果，应保留为参考变化率、低置信度和切板门控的后续回归场景。

## 复现

在仿真器目录启动（本机原生依赖设置见 P0 文档）：

```bash
TALOS_RECORD_DIR=build/live-check TALOS_RECORD_METADATA_ONLY=1 \
  TALOS_RECORD_EVERY=1 TALOS_RECORD_MAX_FRAMES=10000 cargo run --bin daedalus
```

按 F5 开启订阅；确保只有一个命令写端和一个图像消费者。然后在 EKF 目录执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target gimbal_live_validate -j4
mkdir -p build/live-check
EKF_CONTROL_CSV=build/live-check/control.csv \
  ./build/gimbal_live_validate yaml/ekf.yaml build/live-check/feedback.csv 22
python tools/analyze_gimbal_live.py build/live-check/control.csv \
  build/live-check/feedback.csv ../bevy_robomaster_simulator/build/live-check/session-SESSION \
  build/live-check/report
```

该诊断不需要更改生产检测阈值。分析脚本要求存在已发送命令，并必须能在场景记录里联接到命令接收/应用记录，否则不出具“执行机构已验证”的统计。

复现默认视觉运行时，停止诊断工具，再运行：

```bash
EKF_RECORD_DIR=build/vision-check EKF_RECORD_METADATA_ONLY=1 \
  EKF_CONTROL_CSV=build/vision-control.csv ./build/EKF yaml/ekf.yaml
```

元数据模式不能重跑像素级视觉检测。要做视觉离线回放，应另采有 PNG 的稀疏样本，并检查其记录负载和帧年龄。

## 下一步

1. 先采集可达视角下的清晰装甲图像，用真实 marker 投影和可见性校验检测器；离线比较置信度分布及阈值，确定是模型、画面还是筛选问题，再处理角点与 PnP。不能把降低阈值后的数量直接当作成功率。
2. 建立枪口、车体姿态、原始关节角与机械限位之间的映射，向参考层/MPC 提供当前真实可达范围；增加参考变化率和退化观测门控。
3. 用本次接收/应用时间和姿态响应辨识执行机构参数。当前延迟假设为 30 ms，而实测“发送→首次应用”中位约 5.74 ms；应同时计算控制起点到应用的总耗时后再定参数，不能直接替换成单个接收统计。
4. 感知和可达域通过后，再做真实移动/旋转装甲板的视觉闭环、未来真值误差以及物理弹道碰撞验证。

C++ [11/11 CTest 通过](p2-live-tests.txt)，仿真器 [3/3 Talos 定向测试通过](p2-live-simulator-tests.txt)。本次未用定向测试结果覆盖此前已记录的其他旧枚举测试失败。
