# 相机与实机程序

相机取帧和串口姿态匹配由 `capture_frame_reader.cpp` 实现。完整程序的构建说明见仓库根目录 [README.md](../README.md)。

相机 SDK 头文件和动态库需由 MindVision SDK 提供。可单独构建采集检查程序：

```sh
cmake -S . -B build -DMVSDK_ROOT=/path/to/MindVisionSDK
cmake --build build --target mindvision_capture -j
./build/mindvision_capture [相机序号] [保存路径]
```

实机主程序在 `gimbal.enabled: 1` 时，通过共享串口接收 42 字节姿态反馈并发送 10 字节 MPC 角度指令，收发均使用单字节累加和校验。收发协议与伪串口用法见 [串口说明](../io/README.md)。
