#!/usr/bin/env python3
"""Export deterministic geometry cases from the actual GLB, without rendered-image claims.

Requires numpy. No simulation ground truth is fed into the production tracker.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np


def rotation(q):
    x, y, z, w = np.asarray(q) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def axis_rotation(axis, angle):
    q = [0., 0., 0., math.cos(angle/2)]
    q[axis] = math.sin(angle/2)
    return rotation(q)


def ordered(points, normal, up):
    right = np.cross(up, normal)
    right /= np.linalg.norm(right)
    down = np.cross(right, normal)
    indices = sorted(range(4), key=lambda i: points[i] @ down)
    top = sorted(indices[:2], key=lambda i: points[i] @ right)
    bottom = sorted(indices[2:], key=lambda i: points[i] @ right)
    return points[[top[0], bottom[0], bottom[1], top[1]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.asset.read_bytes()
    magic, version, total = struct.unpack_from("<III", raw)
    if magic != 0x46546c67 or version != 2 or total != len(raw):
        raise ValueError("Expected a complete glTF 2 GLB")
    length, kind = struct.unpack_from("<II", raw, 12)
    if kind != 0x4e4f534a:
        raise ValueError("Missing glTF JSON")
    document = json.loads(raw[20:20+length])
    binary_length, kind = struct.unpack_from("<II", raw, 20+length)
    binary = raw[28+length:28+length+binary_length]
    nodes = document["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    cache = {}

    def transform(i):
        if i in cache:
            return cache[i]
        node = nodes[i]
        if "matrix" in node:
            local = np.asarray(node["matrix"]).reshape(4, 4, order="F")
        else:
            local = np.eye(4)
            local[:3, :3] = rotation(node.get("rotation", [0, 0, 0, 1])) @ np.diag(node.get("scale", [1, 1, 1]))
            local[:3, 3] = node.get("translation", [0, 0, 0])
        cache[i] = transform(parent[i]) @ local if i in parent else local
        return cache[i]

    def vertices(i):
        primitive = document["meshes"][nodes[i]["mesh"]]["primitives"][0]
        accessor = document["accessors"][primitive["attributes"]["POSITION"]]
        if accessor["componentType"] != 5126 or accessor["type"] != "VEC3":
            raise ValueError("Unsupported POSITION accessor")
        view = document["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        points = np.array([struct.unpack_from("<3f", binary, offset + j*view.get("byteStride", 12))
                           for j in range(accessor["count"])])
        t = transform(i)
        return points @ t[:3, :3].T + t[:3, 3]

    align = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)
    plates = []
    for i, node in enumerate(nodes):
        if not node.get("name", "").endswith("ARMOR_MARKER"):
            continue
        points = vertices(i) @ align.T
        center = points.mean(axis=0)
        normal = np.cross(points[1]-points[0], points[2]-points[0])
        normal /= np.linalg.norm(normal)
        if normal @ center < 0:
            normal = -normal
        points = ordered(points, normal, np.array([0, 0, 1]))
        prefix = node["name"].removesuffix("MARKER")
        ends = []
        for side in ["L_L", "L_R"]:
            light_i = next(j for j, n in enumerate(nodes) if n.get("name") == prefix+side)
            light = vertices(light_i) @ align.T
            mean = light.mean(axis=0)
            _, vectors = np.linalg.eigh((light-mean).T @ (light-mean))
            axis = vectors[:, -1]
            if axis[2] < 0:
                axis = -axis
            v = (light-mean) @ axis
            ends.append([mean+axis*v.max(), mean+axis*v.min()])
        ends.sort(key=lambda e: (e[0]+e[1]) @ np.cross([0, 0, 1], normal))
        lights = np.array([ends[0][0], ends[0][1], ends[1][1], ends[1][0]])
        plates.append((str(i), node["name"], points, normal, lights))
    if len(plates) != 4:
        raise ValueError("Expected exactly four infantry markers")

    output = args.output
    manifest = output/"manifest.json"
    if output.exists() and (not manifest.exists() or json.loads(manifest.read_text()).get("source") != "asset-projection"):
        raise ValueError("Refusing to overwrite a directory not created by this exporter")
    (output/"frames").mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"schema_version": 1, "source": "asset-projection",
                                   "asset": str(args.asset.resolve()), "asset_sha256": hashlib.sha256(raw).hexdigest(),
                                   "note": "Deterministic GLB geometry fixture; no rendered or detected images."}, indent=2)+"\n")
    camera = {"origin_world": [0., 0., 0.], "optical_to_world": [0., 0., 1., -1., 0., 0., 0., -1., 0.],
              "intrinsics": [1303.675324, 0., 720., 0., 1303.675324, 540., 0., 0., 1.], "distortion": [0.]*5}
    index = []
    for distance in [2., 4., 8.]:
        for pitch, roll in [(0., 0.), (.2, -.1)]:
            for yaw in [0., .35, .8, math.pi/2, 3.13, -3.13, -math.pi/2]:
                seq = len(index)+1
                ns = 1797328800000000000+seq*10000000
                body = axis_rotation(2, yaw) @ axis_rotation(1, pitch) @ axis_rotation(0, roll)
                origin = np.array([distance, .15*math.sin(seq), .2])
                record = {"schema_version": 1, "source": "asset-projection", "sequence": str(seq), "timestamp_ns": str(ns),
                          "simulation_time_s": seq*.01, "simulation_dt_s": .01, "session_id": "asset-projection",
                          "width": 1440, "height": 1080, "image": "", "camera": camera,
                          "case": {"yaw": yaw, "pitch": pitch, "roll": roll, "distance": distance},
                          "targets": [{"robot_id": "fixture-robot", "controlled": False, "origin_world": origin.tolist(),
                                       "yaw": yaw, "yaw_rate": 0.}], "plates": []}
                for plate_id, name, points, normal, lights in plates:
                    world = points @ body.T + origin
                    record["plates"].append({"robot_id": "fixture-robot", "plate_id": plate_id, "name": name,
                                              "center_world": world.mean(axis=0).tolist(), "normal_world": (body @ normal).tolist(),
                                              "corners_world": world.tolist(), "corner_source": "asset-marker",
                                              "light_corners_world": (lights @ body.T + origin).tolist()})
                name = f"frames/{seq:020}-{ns:020}.json"
                (output/name).write_text(json.dumps(record, separators=(",", ":"))+"\n")
                index.append({"sequence": str(seq), "timestamp_ns": str(ns), "record": name})
    (output/"frames.jsonl").write_text("".join(json.dumps(row)+"\n" for row in index))
    print(f"{output}: {len(index)} asset cases, four markers each")


if __name__ == "__main__":
    main()
