# 旋转换面连续跟踪与机动测试

本页为 P4 当时版本的闭环记录。后续已转为 EKF 独立验收，发现并修正核心问题，默认控制关闭；以 [EKF 建模审查](EKF-model-audit.md) 为当前结论。

已解决本次平地纯旋转测试中的连续失联：最新 **0.4 rad/s 慢转、3 rad/s 高速旋转**均无轨迹重置、无观测超时停控。长距离往返平移也已测试，**尚未通过完整连续性验收**：最新零重置，但换向附近仍有 311 ms 的关联中断，触发 5 个停控周期。

本报告对应当前 `EKF` 与本地 `bevy_robomaster_simulator/target/debug/daedalus`，使用真实渲染 RGB 和 Talos 图像/控制接口。全过程关闭仿真发射。P3 的 43 发、43 次命中属于之前的代码和场景，不作为本次改动后的火控验收结果。

## 修改与原因

### 1. PnP 镜像分支与关联噪声

旧记录里，换面附近先有短暂候选缺失，随后多帧已有 PnP 观测却无法关联。持续以旧姿态为迭代初值，会停留在平面姿态的错误分支，滤波器将角度误差解释成位置、速度和倾角变化，最后超时重置。

[src/pnp_solver.cpp](../../src/pnp_solver.cpp) 改为每帧从 IPPE 的两个平面姿态假设出发，各自做 LM 精修、正深度检查和图像重投影比较。历史姿态只作为有界的微小同分判别项，不能覆盖明显更好的图像拟合。没有通过放宽过期时间维持旧轨迹。

[src/plate_association.cpp](../../src/plate_association.cpp) 的位置预筛此前仍使用固定噪声，而联合创新检验和 EKF 更新已使用逐观测各向异性协方差。现在预筛与联合更新使用相同的位置噪声；没有逐观测协方差时仍使用原有配置。回归同时检查高距离不确定度的合理观测和低不确定度的异常观测，后者仍被拒绝。

只重放 P3 已记录的像素角点和同步相机外参，未读取敌方真值：1371 帧中 1352 帧更新、零重置，最长无更新 98.6 ms。这是对 PnP/关联的隔离检查，不是重新执行 RGB 检测。见 [重放统计](P4/old-run-replay.txt)、[逐帧结果](P4/old-run-replay.csv)。

### 2. 斜视灯条的细线与断裂

扩展平移时发现另一个确定的漏检：目标仍在视野中央，斜视外侧灯条却只剩单像素细线或多个短段。原先要求轮廓包围面积至少 3 像素，会移除这些有效灯条。

[src/light_bar_detection.cpp](../../src/light_bar_detection.cpp) 改为按前景支持点数、PCA 轴向长度和长宽比验收。先对二值图做 3×3 膨胀，仅用其连通性把至多两像素间隙的片段分组；拟合和端点仍取自**原始前景像素**。保留同色、近似平行、长度相似、间距、对齐和候选数量限制，防止将相邻两块板的内侧灯条拼接。

新增 [真实失败截帧](../../tests/fixtures/oblique_strips.png) 回归：该帧此前无候选，现在得到两块相邻装甲的局部双灯条候选。另有单像素条、断裂条、过短噪点、异色和发散饰条测试。

### 3. 仿真跟随配置

新增 [ekf_sim_tracking.yaml](../../yaml/ekf_sim_tracking.yaml)，明确关闭火控。20 Hz 角度命令保持、模型 K=50/τ=0.02 下，原先 yaw 瞬时加速度限额 12 rad/s² 对短时命令偏移限制很强；较长平移中实际方向一度落后参考近 20°。跟踪验证配置将模型加速度限额设为 yaw/pitch 120/80 rad/s²，角速度限额仍为 3/2 rad/s。原通用配置和 P3 火控配置的限额没有改写。

这是当前仿真模型的跟随配置，不是实机执行机构辨识结果。附加的独立积分、模型失配和仿真 PID 方程检查通过，见 [配置控制器检查](P4/tracking-profile-actuator-test.txt)。

## 最新实时结果

最终三轮使用相同代码和跟踪配置。北京时间分别为：平移 2026-12-16 23:01:33–23:02:18；慢转 23:02:37–23:03:08；高速旋转 23:03:10–23:03:41。统计只覆盖模型预热后的运动区间，启动时还没有视觉结果的空 tick 不计入运动期连续性。

| 指标 | 慢转 | 高速旋转 | 往返平移 |
| --- | ---: | ---: | ---: |
| 运动区间 | 18.35 s | 18.35 s | 33.01 s |
| 实际目标 yaw 速率中位数 | 0.400 rad/s | 3.000 rad/s | 约 0 |
| 图像帧 / 成功更新帧 | 1081 / 1076 | 1082 / 1079 | 1931 / 1902 |
| 更新比例 | 99.54% | 99.72% | 98.50% |
| 运动中轨迹重置 | **0** | **0** | **0** |
| 最长无成功更新 | **23.4 ms** | **15.6 ms** | **311.1 ms** |
| 成功发送控制 / 控制 tick | **367 / 367** | **367 / 367** | **655 / 660** |
| 连续跟踪判据 | **通过** | **通过** | **未通过** |
| 实际方向相对同一参考时刻方向：中位 / P95 | 0.126° / 2.139° | 0.793° / 3.528° | 0.148° / 1.585° |
| 估计底盘中心 XY 相对四块 marker 均值：中位 / P95 | 70.5 / 109.9 mm | 59.6 / 88.5 mm | 69.5 / 109.1 mm |

这里的连续跟踪判据是：运动期无重置、每个控制 tick 均成功发送、最长无更新小于现有 200 ms 超时。它不代表逐帧都检测成功，也不代表方向误差已经满足火控精度。慢转与高速旋转均实际关联了四个槽位，排除了只保持同一块板的情况。

平移以 J/L 各保持 4 s、往返三轮驱动，配置速度上限 1.5 m/s；**最终实际测得的峰值约 0.858 m/s、位置跨度约 1.693 m**，不能宣称完成持续 1.5 m/s 验收。速度由敌方根位姿在 100 ms 窗口内离线差分，避免将固定物理步长的位姿台阶当作速度尖峰。该轮平移中的两段关联中断仍有候选和 PnP 结果，分别约 0.15 s、0.29 s；后一段使观测年龄超过 200 ms，触发 5 个停控周期，随后自动恢复。

![慢速旋转](P4/current/slow-tracking.png)

![高速旋转](P4/current/fast-tracking.png)

![往返平移，仍有短暂停控](P4/current/translation-tracking.png)

图中枪口与参考的比较，使用参考规定的 Unix 时刻对真实渲染相机方向插值。它是对所选装甲弹道参考的执行误差，不是目标真值命中误差。中心误差的参照是四个装甲 marker 的均值，不是机器人根节点的高度定义。

## 证据与复现

- 最新统计：[慢转](P4/current/slow-summary.json)、[高速旋转](P4/current/fast-summary.json)、[平移](P4/current/translation-summary.json)。每份包含原始运行路径、事件、配置、候选来源、槽位次数及误差。
- 每轮逐帧 CSV、控制 CSV、实际 EKF/仿真器配置与图表均在 [P4/current](P4/current)。三轮所有评估帧都找到相同 sequence/timestamp 的真值记录，覆盖缺失数为 0。
- `P4/initial`、`P4/translation-long-initial` 和 `P4/translation-thin-only` 保留早期统计；原始失败运行还在 `build/p4-live/translation-v2`、`translation-v3`、`translation-v4`。不能将早期不同阶段的结果混作最终样本。
- [15/15 CTest 通过](P4/cpp-tests.txt)。新增覆盖 0.4/3 rad/s 合成多槽换面、错误姿态初值恢复、关联噪声一致性和真实细灯条截帧。本次没有修改仿真器 Rust 源码。

先编译两端，在 Linux/X11 桌面中保持只有这一组仿真器/EKF 使用 IPC。脚本会检查已有进程，创建独立运行目录，不改写仿真器原配置。每个输出目录必须尚不存在。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure

python tools/run_tracking_validation.py slow --output build/tracking-slow
python tools/run_tracking_validation.py fast --output build/tracking-fast
python tools/run_tracking_validation.py translation --hold-seconds 4 --output build/tracking-translation

python tools/analyze_tracking_run.py build/tracking-slow analysis/tracking-recheck
python tools/analyze_tracking_run.py build/tracking-fast analysis/tracking-recheck
python tools/analyze_tracking_run.py build/tracking-translation analysis/tracking-recheck
```

测试驱动只在 EKF 启动前，使用真值发送一次 fire=0 的初始对准；之后仅发送键盘运动输入。在线候选、PnP、关联、EKF、弹道参考和 MPC 均不读取敌方真值。真值用于录制和离线统计。脚本两端关闭发射；退出时停止本次启动的 EKF 与仿真器。所有本次进程已停止。

## 下一项应解决的问题

优先处理平移急停/换向时的短时关联拒绝，保留对应原始像素观测和创新向量，区分近正面 PnP 分支不确定度与恒加速度预测的机动滞后；应考虑将姿态不确定度传入联合观测，再用相同往返场景验收。当前仍有数厘米中心误差、慢转角速度尖峰和换板参考方向跳变，尚不适合把“连续控制”当作“高精度预测”完成。

之后再提高实际平移速度，测试旋转与平移同时发生、遮挡重捕获、坡面。新视觉实现和较高加速度配置尚未重新验收仿真火控；本报告没有新增命中率结论。
