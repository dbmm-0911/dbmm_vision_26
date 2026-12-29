# 云台串口收发

**IMCA Vision 在 MPC 跟随模式下使用同一个串口收发。** [相机程序](../camera/capture_frame_reader.cpp) 接收姿态并匹配图像，[控制调度器](../src/control_scheduler.cpp) 计算有效的 `plan.command_angle` 后，通过主程序回调异步下发角度。

以下方向均以视觉主机为准。独立接收程序默认打开 STM32 的 `/dev/ttyACM0`，相机程序按 YAML 中的 `serial_device` 打开设备。串口参数为 **115200、8N1、无流控**。

| 项目 | RX 接收反馈 | TX 发送指令 |
| --- | --- | --- |
| 数据方向 | 下位机 → 视觉主机 | 视觉主机 → 下位机 |
| C++ 接口 | [`io::Hi229Serial`](yuntai_pose_receive.hpp) | [`io::YuntaiPoseSender`](yuntai_pose_send.hpp) |
| 一帧 | 48 字节，含 12 个 float32 | 10 字节，含 pitch 和 yaw |
| 默认缓冲 | 最近 256 帧，满时覆盖最早的历史帧 | 等待发送的 8 帧，满时覆盖最早的待发帧 |

跟随模式以 `O_RDWR` [打开并配置串口](serial_port.cpp)，收发线程共享同一文件描述符，各自维护缓冲。STM32 USB 虚拟串口实测约每毫秒接收一帧。默认 MPC 控制周期为 50 ms（20 Hz）。

发送帧为 `AA | DATA | sum`，字段间无填充。帧头和校验和各占 1 字节。DATA 由小端 float32 组成。计算时从 `0xAA` 开始逐字节累加 DATA，取低 8 位，即 `sum = (0xAA + Σ DATA[i]) & 0xFF`。校验字节本身不参与计算。

## 只读查看三轴角度

在 `io` 目录下运行，无需相机 SDK。

```sh
cmake -S . -B build
cmake --build build --target yuntai_pose_receive -j
./build/yuntai_pose_receive /dev/ttyACM0
```

[独立接收程序](yuntai_pose_receive_main.cpp) 只读串口，不发送控制指令。省略设备路径时使用 `/dev/ttyACM0`。终端每 50 ms 左右原地刷新最新的 pitch、yaw、roll，单位为度。重定向输出时每次打印一行。按 Ctrl+C 退出。断线后自动重连，无有效帧时继续等待。请先退出接收程序再启动使用同一串口的相机程序，以免两个进程分走数据。

## 实机跟随

[默认配置](../yaml/imca_vision.yaml) 使用 `runtime.stage: mpc_follow`、`gimbal.enabled: 1` 和 `camera.use_synchronized_pose: 1`。构建和启动见[相机说明](../camera/README.md)。`ekf_only`、`reference_preview` 或关闭 `gimbal.enabled` 时只接收反馈。

收发角度均为度，**抬头时 pitch 为负**。反馈的原始数值保持不变，转成四元数后，MPC 内部的仰角向上为正。发送时按下表把 MPC 的绝对角度换成下位机字段。

| 发送字段 | MPC 输入（弧度） | 线上数值（度） |
| --- | --- | --- |
| `olj_pitch` | `command_angle[1]` | `−pitch × 180 / π` |
| `olj_yaw` | `command_angle[0]` | `yaw × 180 / π`，保留连续展开值 |

例如抬头 10°、yaw 为 25° 时，串口收发均为 `pitch = -10`、`yaw = 25`。调度器在启动、失去跟随、数据超时或退出时发出的解除标记只清空待发队列，不下发占位零角度。已开始写的帧会继续写完。协议没有单独的停止字段，下位机需自行处理后续指令中断。

## RX · 下位机发给主机

接收包为 48 字节，全部为小端 float32：

| 字节偏移 | 内容 |
| --- | --- |
| 0 | head = 170.0f，字节 00 00 2A 43 |
| 4、8、12 | pitch、roll、yaw 角度 |
| 16、20、24 | pitch、roll、yaw 角速度 |
| 28、32、36 | pitch、roll、yaw 角加速度 |
| 40 | 发包时间，毫秒 |
| 44 | float 校验和 |

校验和从帧头值 170 开始累加 9 个测量值。负值按 0 计，非负值截去小数后取低 8 位。累加结果取低 8 位，以 float32 存储。时间戳不参与校验。

例如，按帧内顺序，角度为 `1、-2.5、3.25`（pitch = 1、roll = -2.5、yaw = 3.25），角速度为 `4、5、6`，角加速度为 `7、8、9`。校验和为 `170 + 1 + 0 + 3 + 4 + 5 + 6 + 7 + 8 + 9 = 213`，写入 `213.0f`。

三组均按 **pitch、roll、yaw** 排列。同步姿态匹配成功时，控制线程通过 `ControlInput::camera.motion` 获取该包的三轴角速度、角加速度、设备时间戳和主机收包纳秒时间。控制报告的 `motion` 和帧记录的 `gimbal_motion` 保留下位机原值。角速度为 °/s，角加速度为 °/s²。双轴 MPC 按 [yaw, -pitch] 转成 rad/s 和 rad/s²（下位机抬头为负），用限幅后的角加速度从同步后的姿态时刻外推角度和角速度到控制时刻，再以此为初态求解。roll 仅记录。无运动数据时使用姿态差分估速、零加速度。

[接收线程](yuntai_pose_receive.cpp) 保留半帧并逐帧解析连续数据。确认帧头后，主机重新计算校验和并与下位机发送的 `sum` 比较。只有校验一致且十个浮点数均有限的帧才写入姿态缓存。遇到坏帧时逐字节向后查找下一帧。

- `read_pose(pose, timeout_ms)` 顺序取出未读帧。默认等 100 ms，传 0 立即返回，负数代表一直等待。超时或断线且无未读帧时返回 `false`。
- `pose_at(capture, max_age)` 立即查询取图时刻及之前、年龄不超过上限的最新姿态。它与顺序读取互不影响。无匹配或已断线时返回空值。

### 相机如何选帧

[串口配置](../yaml/imca_vision.yaml) 位于 `camera_input` 段。收发共用 `serial_device` 和 `serial_baud`。接收历史 `serial_buffer_capacity` 默认 256 帧，发送队列 `serial_send_buffer_capacity` 默认 8 帧，匹配时限 `serial_max_age_ms` 默认 50 ms。

相机、姿态和 EKF 共用 `steady_clock`。SDK 返回图像时记录 `processing_started`。用 MindVision 的 `uiTimeStamp`（每格 100 μs）恢复帧间隔，允许 500 ppm 正向漂移，并以最早到达时间约束偏移。支持 32 位回绕，计数重复或时间差异常（至少 250 ms）时重新锚定到返回时刻。映射结果直接作为相机主时间 T，即 `captured_at`。EKF 按 T 的差值更新。图像的 Unix 时间用于记录和展示。

`imu_to_camera_offset_ms` 表示同一事件的相机时间减 IMU 时间，单位为毫秒，支持带符号小数，默认 0。相机晚 7 ms 填 7，早 3 ms 填 -3。匹配时用 Q = T − 偏移量查询原始 IMU 历史。偏移量只用于图像匹配，控制线程的实时反馈保持原时间。

图像转换结束后，`bracket_at` 非阻塞查询 Q 两侧的样本。必须有不晚于 Q 且未过期的前样本。精确命中直接使用，有后样本且两包间距不超过匹配时限、设备时间连续时，按同步时间做四元数 SLERP。否则按前样本的三个欧拉角速度外推最多 5 ms，之后保持。无有效前样本时仍交付图像，但位姿为空。控制线程独立读取最新原始反馈。

帧记录的 `capture_steady_ns` 为 T。以下字段位于 `gimbal_motion`，原始测量值取自前样本。

- `device_timestamp` 是下位机发送的 float32 毫秒值。
- `received_ns` 是主机读取完成的纳秒值，同一批帧共用。
- `synchronized_ns` 是估算的姿态时间。以批内末帧为锚点，按下位机时间差还原帧间距。跨批选择较早的到达时间估计，沿用每秒 500 微秒的正向漂移上限。段内映射非递减且不晚于收包时刻。
- `imu_query_ns` 是 IMU 时间轴上的 Q。
- `orientation_ns` 是图像姿态实际对应的相机时间。它与 T 的差值表示受外推上限影响的剩余时间差。
- `interpolation_end_ns` 是用于插值的后样本同步时间，未插值时为 0。

未设置新参数时，旧配置按 `camera_delay_ms - imu_delay_ms` 换算，仅保留相对偏移。相机相对真实曝光中心的固定延迟仍然存在。偏移为负时，Q 可能晚于最新收到的样本，超过 5 ms 的外推部分不会得到补偿，可用 `capture_steady_ns - orientation_ns` 检查残差。改变曝光、分辨率、串口波特率或固件后应复查。

### 同步异常与离线检查

首次启动可使用首包。断线、IMU 时间回退、相邻设备时间跳变或批内跨度达到 250 ms、跨批首包设备增量与主机经过时间相差至少 250 ms 时，历史查询隔离旧段。新段须有两个设备时间和映射时间均递增的样本才恢复匹配，无需等待下一次读取。例如同批 `1000、0、1 ms` 仅用后两包恢复，保留 1 ms 间隔。原始 FIFO 仍可读到同批旧包，其映射时间为 0。IMU 的 float32 毫秒值可能因精度重复，重复值不能确认恢复。协议未定义回绕模数，按回退处理。相机 32 位计数器仍按无符号差值处理回绕。

启用 `EKF_RECORD_DIR` 后，异步写入的 `frames/*.json` 顶层包含以下字段。纳秒和计数器字符串按整数读取。

- `camera_ticks_100us` 是相机原始计数，每格 100 μs。`camera_arrival_steady_ns` 和 `capture_steady_ns` 分别是 SDK 返回和映射后的采集时刻，均为主机单调时钟纳秒。`timestamp_ns` 为 Unix 纳秒。
- `latest_imu_device_ms` 是查询时最新 IMU 设备毫秒值，`latest_imu_received_ns` 和 `latest_imu_mapped_ns` 为主机单调时钟收包时间和映射估计，接收时间为 0 表示无包。最新包可能与用于图像匹配的 `gimbal_motion` 前样本不同。
- `clock_reset_count` 累计 IMU 切段和断线次数，`timestamp_regression_count` 仅累计设备时间严格回退次数。`sync_valid` 为 1 表示本帧获得匹配姿态，为 0 时可能正在恢复、缺包或样本过期。即使两帧之间已恢复，计数变化仍可见。

按序号排序，检查缺帧并按重置计数分段。对有效帧统计 `imu_query_ns - synchronized_ns` 和 `capture_steady_ns - orientation_ns` 的 P50、P95、P99。对最新 IMU 样本去重后，比较相邻收包间隔与设备间隔（统一单位）的差值分布观察抖动。长窗口比较两者累计增量的相对差（乘 10⁶ 得 ppm）观察漂移趋势，注意批量收包、异步丢帧及传输抖动。记录按图像采样，不含每个串口包。不同设备时钟的原点不同，直接相减无法得到绝对延迟。

## TX · 主机发给下位机

**主机按 10 字节发送一条指令。** 帧头后依次写入 pitch、yaw 和校验和。连续发送时，校验字节后紧接下一帧的帧头。

| 字节偏移 | 类型 | 指令内容 |
| --- | --- | --- |
| 0 | uint8 | 固定帧头 `AA` |
| 1–4 | float32 | `olj_pitch` |
| 5–8 | float32 | `olj_yaw` |
| 9 | uint8 | `sum`，覆盖帧头和偏移 1–8 的数据 |

[发送器](yuntai_pose_send.cpp) 直接编码下位机角度。实机主程序在入队前完成单位和方向换算。独立程序直接输入度数，抬头为负，使用 `YuntaiPoseSenderConfig` 的默认波特率和缓冲容量，不读取相机 YAML。

- `send(pose)` 复制整帧入队，不等待串口。角度非有限或已检测到断线时返回 `false`。正在写的帧独立保存，短写时续写剩余字节。
- `discard_pending()` 取消仍在应用层队列中等待的指令，已交给驱动的字节无法撤回。
- `dropped_frames()` 返回因队列已满或连接失效而丢弃的累计帧数。它不统计驱动或下位机丢失的帧。
- `flush(timeout_ms)` 等待保留的帧全部交给系统驱动。默认等 100 ms，传 0 立即查询，负数代表一直等待。超时或写入失败返回 `false`。协议没有下位机接收确认。析构时最多等 100 ms 清空应用层队列。

### 自动重连

启动时设备缺失，或运行中出现挂断、读写错误时，接收线程按原路径约每 250 ms 重试。仅发送模式在后续调用 `send` 时尝试重新打开。断线会清空姿态历史、半帧和时间锚点，旧连接的指令不会转发到新连接。串口仍在线但没有数据时，过期姿态由匹配时限过滤。

拔插后设备编号可能改变。建议将 `serial_device` 配置为对应的 `/dev/serial/by-id/...` 稳定路径。

## 构建与验证

在 `io` 目录下使用 Linux 和 C++20 构建。两项测试使用伪终端，无需相机 SDK 或云台。

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- [接收测试](../tests/hi229_serial_test.cpp) 覆盖反馈帧的全部 47 个拆分位置、连续帧、校验错误、异常值、错位恢复、缓冲覆盖、时间匹配和四元数转换。
- [发送测试](../tests/yuntai_pose_send_test.cpp) 逐字节检查连续两帧共 20 字节，并覆盖串口参数、缓冲覆盖、同设备双向收发、断线和退出。暂停输出并向容量为 3 的队列提交 100 帧，恢复后应按顺序发出第 98、99、100 帧。

### 独立发送程序

```sh
./build/yuntai_pose_send /dev/ttyUSB0
```

每行只输入 `pitch yaw`，按回车提交一帧，也支持管道输入。多余的第三列会触发输入错误。按 Ctrl+D 结束输入，程序等待驱动接收队列中的帧，超时或断线会报错。

输入 `1.0 -2.5` 对应以下 10 字节，末字节 `49` 是累加和的低 8 位。

```text
AA 00 00 80 3F 00 00 20 C0 49
```

### C++ 同一串口收发示例

链接 CMake 目标 `hi229_serial`。在循环外创建收发对象，下例读取一帧反馈，再发送一帧示例指令。

```cpp
#include "yuntai_pose_receive.hpp"
#include "yuntai_pose_send.hpp"

int main() {
    auto port = std::make_shared<io::SerialPort>("/dev/ttyUSB0", 115200);
    io::Hi229Serial rx(port, 256);
    io::YuntaiPoseSender tx(port, 8);

    io::Hi229Pose feedback;
    if (!rx.read_pose(feedback, 100)) return 1;
    if (!tx.send({.olj_pitch = 1.0f, .olj_yaw = -2.5f})) return 1;

    // 停止提交后再等待写完，避免每帧都等待串口。
    return tx.flush(500) ? 0 : 1;
}
```

### IMU 历史诊断

默认接收历史为 256 包，已有自定义 YAML 仍按其 serial_buffer_capacity 生效。每帧 JSON 和 IMCA_TRACK_TRACE 使用同一次查询锁内快照。imu_history_count 是当前连接已恢复时间段内仍保留的包数（含查询之后的包），imu_oldest_mapped_ns 是最老包映射的单调时钟纳秒，imu_oldest_age_ns 是查询减最老映射时间（负值表示查询早于整段历史），imu_history_span_ns 是最新减最老的纳秒跨度。无包、断连或恢复中四项均为 0，以包数区分单包零跨度。JSON 中纳秒值为十进制字符串，旧录制缺字段表示未知。50 ms 前样本年龄限制不变。
