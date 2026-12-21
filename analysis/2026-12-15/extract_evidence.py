#!/usr/bin/env python3
"""Recompute offline evidence; does not run or control the simulator."""
import csv
import json
import math
from pathlib import Path
import re
import statistics
import struct

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT.parent / "bevy_robomaster_simulator"
OUT = Path(__file__).resolve().parent


def percentile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p
    lower = int(index)
    return values[lower] + (index - lower) * (values[min(lower + 1, len(values) - 1)] - values[lower])


keys = ["capture_to_read", "capture_to_tracking", "capture_to_gui", "inference", "tracking", "result_queue"]
csv_path = ROOT / "build/tensorrt-verification-qjlsss7g/frames.csv"
with csv_path.open() as source:
    all_rows = list(csv.DictReader(source))
rows = [row for row in all_rows if int(row["window"]) > 0]
csv_metrics = {}
for key in keys:
    values = [float(row[key]) for row in rows]
    csv_metrics[key] = dict(mean_ms=statistics.mean(values), p50_ms=statistics.median(values),
                            p95_ms=percentile(values, .95), max_ms=max(values))

windows = []
current = None
log_path = ROOT / "build/talos_gimbal_ekf.log"
with log_path.open() as source:
    for line in source:
        match = re.search(r"Refreshes: (\d+) / (\d+)  elapsed_s=([\d.]+)  processing_fps=([\d.]+)", line)
        if match:
            current = dict(frames=int(match[2]), elapsed_s=float(match[3]), fps=float(match[4]))
            windows.append(current)
        match = re.match(r"(capture_to_read|capture_to_tracking|capture_to_gui|inference|tracking|result_queue)\s+([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)", line)
        if match and current is not None:
            current[match[1]] = list(map(float, match.groups()[1:]))
# Explicit outlier policy: discard windows containing >= 1 s capture-to-tracking age.
# These are window summaries, so a pooled per-frame P95 cannot be recovered.
selected = [w for w in windows if w.get("capture_to_tracking", [0, 0, 0, math.inf])[3] < 1000]
log_metrics = {}
for key in keys:
    usable = [w for w in selected if key in w]
    log_metrics[key] = dict(
        weighted_mean_ms=sum(w[key][0] * w["frames"] for w in usable) / sum(w["frames"] for w in usable),
        median_window_mean_ms=statistics.median(w[key][0] for w in usable),
        median_window_p95_ms=statistics.median(w[key][2] for w in usable),
        max_ms=max(w[key][3] for w in usable))

asset_path = SIM / "assets/vehicle.glb"
with asset_path.open("rb") as source:
    source.read(12)
    length, kind = struct.unpack("<II", source.read(8))
    assert kind == 0x4e4f534a
    gltf = json.loads(source.read(length))
nodes = {node.get("name"): node for node in gltf["nodes"]}


def bounds(name):
    node = nodes[name]
    primitive = gltf["meshes"][node["mesh"]]["primitives"][0]
    accessor = gltf["accessors"][primitive["attributes"]["POSITION"]]
    return accessor["min"], accessor["max"]


left, right = bounds("1_ARMOR_L_L"), bounds("1_ARMOR_L_R")
centers = [[(lo + hi) / 2 for lo, hi in zip(*box)] for box in (left, right)]
spacing = math.dist(*centers)
roots = {name: node["translation"] for name, node in nodes.items() if name and name.endswith("ARMOR_ROOT")}
front_back = roots["1_ARMOR_ROOT"], roots["2_ARMOR_ROOT"]
left_right = roots["3_ARMOR_ROOT"], roots["_ARMOR_ROOT"]
geometry = dict(
    note="Asset-space node/bounding-box measurements, not rendered HSV endpoints or calibrated PnP object points.",
    roots=roots,
    front_back_half_separation_m=math.dist(*front_back) / 2,
    left_right_half_separation_m=math.dist(*left_right) / 2,
    side_minus_front_height_m=left_right[0][1] - front_back[0][1],
    light_center_spacing_m=spacing,
    light_local_z_extent_m=[box[1][2] - box[0][2] for box in (left, right)],
    light_local_bounds=dict(left=left, right=right),
    pnp_config_width_m=.135, pnp_config_height_m=.055)

result = dict(
    csv=dict(source=str(csv_path), total_frames=len(all_rows), retained_frames=len(rows),
             exclusion="window == 0 (first 120 frames)", metrics=csv_metrics),
    log=dict(source=str(log_path), total_windows=len(windows), retained_windows=len(selected),
             exclusion="max capture_to_tracking >= 1000 ms", retained_frames=sum(w["frames"] for w in selected),
             aggregate_fps=sum(w["frames"] for w in selected) / sum(w["elapsed_s"] for w in selected),
             metrics=log_metrics),
    geometry=dict(source=str(asset_path), **geometry),
    limitations=["Historical runs have different times/configurations and are not a controlled A/B test.",
                 "Timing records do not establish valid detection, association, or gimbal tracking accuracy.",
                 "No live simulator IPC files existed during this analysis."])
target = OUT / "evidence.json"
target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(target)
