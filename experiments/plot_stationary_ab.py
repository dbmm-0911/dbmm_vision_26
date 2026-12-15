#!/usr/bin/env python3
"""Generate standalone figures and a Chinese report from the paired C++ experiment."""
import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=Path("experiments/results/stationary_ab"))
    args = parser.parse_args()
    root = args.directory
    with (root / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["scenario"], row["variant"])].append(row)
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    variants = ["baseline", "stationary_zupt"]
    colors = ["#2474b5", "#db6b27"]

    def values(scenario, variant, field):
        return np.asarray([float(row[field]) for row in groups[(scenario, variant)]])

    def mean(scenario, variant, field):
        data = values(scenario, variant, field)
        data = data[np.isfinite(data)]
        return float(np.mean(data)) if data.size else float("nan")

    labels = {
        "static_ideal": "Exact observations", "static_position": "1 plate / position noise",
        "static_pose": "1 plate / pose noise", "static_two_plates": "2 plates / pose noise",
        "static_noisy": "1 plate / high noise", "static_irregular": "1 plate / irregular frames",
        "stop_move_stop": "Stop / move / stop", "slow_translation": "Slow translation",
        "rotating_center_fixed": "Rotation / fixed center",
    }
    static = [s for s in scenarios if s.startswith("static_") and s != "static_ideal"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    metrics = [
        ("current_std_3d_mm", "Current center jitter (3D standard deviation)", False),
        ("future_std_3d_mm", "+1 s prediction jitter (log scale)", True),
        ("current_rmse_mm", "Current center error relative to truth (RMSE)", False),
        ("bias_3d_mm", "Current center bias relative to truth", False),
    ]
    x = np.arange(len(static))
    for ax, (field, title, logarithmic) in zip(axes.flat, metrics):
        for index, variant in enumerate(variants):
            data = [values(s, variant, field) for s in static]
            ax.bar(x + (index - 0.5) * 0.36, [np.mean(a) for a in data], 0.36,
                   yerr=[np.std(a, ddof=1) if len(a) > 1 else 0 for a in data], capsize=3,
                   color=colors[index], label=["Baseline", "Stationary + zero velocity/acceleration"][index])
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_ylabel("mm")
        ax.set_xticks(x, [labels[s].replace(" / ", "\n") for s in static], fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        if logarithmic:
            ax.set_yscale("log")
    axes[0, 0].legend(frameon=False, fontsize=9)
    seeds = sorted({int(row["seed"]) for row in rows})
    fig.suptitle(f"Stationary constraints: less jitter does not always mean less error\n"
                 f"Paired synthetic observations; {len(seeds)} seeds; bars = mean, whiskers = seed standard deviation",
                 fontsize=14, weight="bold")
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)

    trace = np.genfromtxt(root / "trace.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    static_trace = trace[(trace["scenario"] == "static_pose") & (trace["time"] >= 5)]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    for axis_index, axis in enumerate("xyz"):
        for column, future in enumerate([False, True]):
            ax = axes[axis_index, column]
            for index, variant in enumerate(["baseline", "zupt"]):
                estimated = static_trace[f"{variant}_{'future_' if future else ''}{axis}"]
                truth = static_trace[f"{'future_' if future else ''}truth_{axis}"]
                ax.plot(static_trace["time"], (estimated - truth) * 1000, color=colors[index],
                        linewidth=1.1, label=["Baseline", "Stationary constraints"][index])
            ax.axhline(0, color="#333333", linewidth=0.7, linestyle="--")
            ax.set_ylabel(f"{axis.upper()} error / mm")
            ax.grid(alpha=0.2)
    axes[0, 0].set_title("Current center: bias remains visible")
    axes[0, 1].set_title("+1 s forecast: velocity/acceleration noise suppressed")
    axes[0, 0].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Time / s")
    fig.suptitle(f"One stationary plate, seed {seeds[0]}: identical observations", fontsize=14, weight="bold")
    fig.savefig(root / "static_trace.png", dpi=160)
    plt.close(fig)

    movement = trace[trace["scenario"] == "stop_move_stop"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    axes[0].plot(movement["time"], movement["truth_y"], "--", color="#333333", label="Truth")
    for index, variant in enumerate(["baseline", "zupt"]):
        axes[0].plot(movement["time"], movement[f"{variant}_y"], color=colors[index],
                     linewidth=1.1, label=["Baseline", "Stationary constraints"][index])
        error = np.sqrt(sum((movement[f"{variant}_{axis}"] - movement[f"truth_{axis}"]) ** 2 for axis in "xyz"))
        axes[1].plot(movement["time"], error * 1000, color=colors[index], linewidth=1.1)
    axes[0].set_ylabel("Y center / m")
    axes[0].legend(frameon=False, ncol=3)
    axes[1].set_ylabel("3D center error / mm")
    axes[2].step(movement["time"], movement["stationary"], where="post", color=colors[1], label="Detected stationary")
    axes[2].step(movement["time"], 1 - movement["true_moving"], where="post", color="#555555", linestyle="--",
                 label="Truth speed <= 0.04 m/s")
    axes[2].set_ylabel("State")
    axes[2].set_yticks([0, 1])
    axes[2].set_xlabel("Time / s")
    axes[2].legend(frameon=False, ncol=2)
    for ax in axes:
        ax.axvline(5, color="#999999", linestyle=":")
        ax.axvline(8.5, color="#999999", linestyle=":")
        ax.grid(alpha=0.2)
    fig.suptitle("Motion recovery: detect release delay and residual bias, not just stillness", fontsize=14, weight="bold")
    fig.savefig(root / "motion_recovery.png", dpi=160)
    plt.close(fig)

    chinese_labels = {
        "static_ideal": "无噪声单板", "static_position": "单板：1 cm 位置噪声",
        "static_pose": "单板：1 cm + 0.03 rad 姿态噪声", "static_two_plates": "双板：1 cm + 0.03 rad 姿态噪声",
        "static_noisy": "单板：3 cm + 0.06 rad 高噪声", "static_irregular": "单板：不规则采样",
        "stop_move_stop": "停止—运动—再停止（末段静止）", "slow_translation": "约 0.078 m/s 平移",
        "rotating_center_fixed": "中心不动、车体以 0.5 rad/s 旋转",
    }
    table = ["| 场景 | 当前中心抖动 mm，基线→约束 | +1 s 抖动 mm，基线→约束 | 当前中心 RMSE mm，基线→约束 |",
             "| --- | ---: | ---: | ---: |"]
    for scenario in scenarios:
        comparisons = []
        for field in ["current_std_3d_mm", "future_std_3d_mm", "current_rmse_mm"]:
            comparisons.append(f"{mean(scenario, variants[0], field):.2f} → {mean(scenario, variants[1], field):.2f}")
        table.append(f"| {chinese_labels[scenario]} | " + " | ".join(comparisons) + " |")
    release = values("stop_move_stop", "stationary_zupt", "release_delay_s")
    reentry = values("stop_move_stop", "stationary_zupt", "reentry_delay_s")
    baseline_hash = subprocess.check_output(["git", "rev-parse", "main"], text=True).strip()
    report = f"""# 静止检测与零运动约束 A/B 实验

实验分支：`experiment/stationary-zupt`；基线提交：`{baseline_hash}`。

结论：静止检测和软零速度/零加速度约束显著减小当前中心、尤其未来一秒预测的抖动；但单板条件下平均偏差及重新起步的迟滞增加，不能只凭曲线更平就认为定位更准。双板条件下，本组实验的抖动和定位 RMSE 均下降。保留独立实验分支供评估。

## 对照方法

- 两组使用完全相同的初始化、原始观测、时间戳、已知槽位匹配及原始 Q/R 参数；仅切换 `tracker.stationary.enabled`，不更改过程噪声。
- 每场景 {len(seeds)} 个配对随机种子（{seeds[0]}～{seeds[-1]}），每个样本约 15 秒。常规采样 60 Hz；不规则采样周期为 1/30、1/90、1/60、1/60 秒循环。
- 输入是合成的 **PnP 之后、跟踪坐标系下的三维板中心及完整姿态**，不是 Talos 实测，也没有模拟像素检测误差、错误关联或云台闭环。已知几何生成真值；初始化本身也使用同源带噪观测。
- 除停止—运动—再停止外，指标在第 5 秒后统计；停止—运动—再停止的静态指标仅统计 10～14 秒，避免把两个静止阶段的不同偏差混成抖动。
- “3D 抖动”是 `sqrt(σx²+σy²+σz²)`；RMSE 相对真值计算，包含偏差。表内为逐种子指标的算术平均；图中误差条是种子间标准差。
- 慢速平移和旋转场景中的标准差是跟踪误差标准差，不能称作物体本身的静止抖动。

## 结果

{chr(10).join(table)}

![配对指标](comparison.png)

![代表性单板轨迹](static_trace.png)

## 静止与运动转换

- 运动在 5 秒开始，以 0.8 m/s² 的标量加速度升到 0.4 m/s，沿 `[0.7,0.6,0.3]` 方向运动；实际合速度约 0.388 m/s。8 秒开始减速，8.5 秒停止。
- 静止约束解除延迟：平均 **{np.mean(release):.3f} s**，范围 {np.min(release):.3f}～{np.max(release):.3f} s；再次检测为静止的延迟平均 **{np.mean(reentry):.3f} s**。
- 运动阶段当前中心 RMSE：基线 **{mean('stop_move_stop','baseline','moving_rmse_mm'):.2f} mm**，加入约束 **{mean('stop_move_stop','stationary_zupt','moving_rmse_mm'):.2f} mm**。启动迟滞是明确代价。
- 约 0.078 m/s 持续平移、0.5 rad/s 原地旋转场景均未触发零运动约束，两个分支的中心结果逐样本相同。小于检测阈值的极慢漂移仍可能暂时判静止，不应据此宣称可检测任意小运动。

![运动恢复](motion_recovery.png)

## 实现与局限

检测只使用同槽位原始世界坐标、窗口拟合速度、前后段均值位移、姿态趋势及固定锚点，不使用被约束后的估计速度作为唯一判据。窗口为 1 秒，进入确认 0.2 秒；退出使用独立的位移/速度阈值与 0.05 秒确认。观测间隙或切换到没有共同锚点的槽位会重新积累数据。

确认静止后，每 50 ms 将 `v=0,a=0` 作为六维虚拟观测融合；标准差分别为 0.02 m/s 和 0.08 m/s²，协方差使用 Joseph 更新，不硬清零。伪观测只在有效真实观测更新后应用。单板下中心、半径和姿态的可观测性有限，降低动态自由度可能留下/改变位置偏差；目前结果不能支持只依据抖动下降就替换基线。

## 复现

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
./build/stationary_ab --seeds {len(seeds)} --first-seed {seeds[0]} --output experiments/results/stationary_ab
python3 experiments/plot_stationary_ab.py experiments/results/stationary_ab
```

`summary.csv` 包含所有种子、每轴标准差、3D 抖动、偏差、RMSE 和检测延迟；`trace.csv` 保存每场景首个种子的逐帧真值、观测及两组输出。测试检查数值稳定、约束开关、无噪声不引入误差、抖动改善、运动退出、持续移动不误锁；通过测试不代表所有精度指标都优于基线。
"""
    (root / "REPORT.md").write_text(report)
    metadata = {"baseline_commit": baseline_hash, "branch": "experiment/stationary-zupt", "seeds": seeds,
                "scenarios": scenarios, "synthetic": True, "q_r_changed": False,
                "release_delay_s": float(np.mean(release)), "reentry_delay_s": float(np.mean(reentry))}
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(root / "REPORT.md")


if __name__ == "__main__":
    main()
