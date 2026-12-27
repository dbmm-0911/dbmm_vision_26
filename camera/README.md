# 相机与实机程序

相机取帧和串口姿态匹配由 `capture_frame_reader.cpp` 实现。完整程序的构建说明见仓库根目录 [README.md](../README.md)。

相机 SDK 头文件和动态库需由 MindVision SDK 提供。可单独构建采集检查程序：

```sh
cmake -S . -B build -DMVSDK_ROOT=/path/to/MindVisionSDK
cmake --build build --target mindvision_capture -j
./build/mindvision_capture [相机序号] [保存路径]
```

实机主程序在 `gimbal.enabled: 1` 时，通过共享串口接收 48 字节姿态反馈并发送 10 字节 MPC 角度指令。接收包为 12 个小端 float32，末尾校验值是帧头与 9 个测量值的 8 位累加和（负值按 0 计，非负值截去小数后取低 8 位，结果以 float 存储，时间戳不参与）；发送包使用单字节累加和校验。收发协议与伪串口用法见 [串口说明](../io/README.md)。

主程序和采集检查程序均在启动时加载 `camera/mind_camera.cfg`（路径在构建时确定）。配置加载失败会报错并停止启动。当前参数为 1280×1024、关闭自动曝光、曝光约 9996.83 µs、模拟增益 64、关闭自动白平衡；其余参数由 SDK 完整导入。修改该文件后重启程序即可生效。
