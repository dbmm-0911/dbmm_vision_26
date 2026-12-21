"""Exercise the actual GLB and executable, including rejected cross-frame joins."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

exporter, asset, binary, config = sys.argv[1:]


def run(args, succeeds=True):
    result = subprocess.run(args, text=True, capture_output=True)
    if (result.returncode == 0) != succeeds:
        raise AssertionError(result.stdout + result.stderr)
    return result


with tempfile.TemporaryDirectory(prefix="ekf-p0-replay-") as temp:
    dataset = Path(temp)/"dataset"
    run([sys.executable, exporter, asset, str(dataset)])
    run([binary, str(dataset), config])
    summary = json.loads((dataset/"validation/summary.json").read_text())
    assert summary["frames"] == 42 and summary["visible_plates"] >= 42
    assert summary["geometry_passed"] == 1
    assert summary["calibrated_position_error_m"]["max"] < .002
    assert summary["configured_position_error_m"]["mean"] > .001
    # Validate determinism without borrowing target truth into any tracker path.
    original = (dataset/"validation/summary.json").read_bytes()
    run([binary, str(dataset), config])
    assert original == (dataset/"validation/summary.json").read_bytes()
    # Synthetic observations are test inputs only. Replay uses the real PnP/association/EKF;
    # the tracker cannot read the target IDs or any of the truth positions.
    result_dir = Path(temp)/"results"
    (result_dir/"frames").mkdir(parents=True)
    for row in (dataset/"frames.jsonl").read_text().splitlines():
        entry=json.loads(row);frame=json.loads((dataset/entry["record"]).read_text())
        cam=frame["camera"];rotation=np.array(cam["optical_to_world"]).reshape(3,3);origin=np.array(cam["origin_world"])
        k=np.array(cam["intrinsics"]).reshape(3,3);detections=[]
        for plate in frame["plates"]:
            points=np.array(plate["corners_world"]);center=np.array(plate["center_world"])
            if np.array(plate["normal_world"]) @ (origin-center) <= 0:continue
            optical=(points-origin) @ rotation
            if np.any(optical[:,2] <= .1):continue
            pixels=optical @ k.T;pixels=pixels[:,:2]/pixels[:,2:]
            if np.any(pixels[:,0]<0) or np.any(pixels[:,0]>=frame["width"]) or np.any(pixels[:,1]<0) or np.any(pixels[:,1]>=frame["height"]):continue
            x,y=pixels.min(axis=0);right,bottom=pixels.max(axis=0)
            detections.append({"confidence":1.,"box":[int(x),int(y),int(right-x+1),int(bottom-y+1)],"keypoints":pixels.tolist(),"keypoint_confidence":[1.]*4})
        result={"schema_version":1,"source":"ekf-results","sequence":frame["sequence"],"timestamp_ns":frame["timestamp_ns"],
                "raw_detections":detections,"refined_detections":detections,
                "camera":{"optical_to_tracking":cam["optical_to_world"],"origin":cam["origin_world"],"reference_origin_world":[0.,0.,0.]}}
        (result_dir/entry["record"]).write_text(json.dumps(result))
    run([binary,str(dataset),config,"--results",str(result_dir)])
    before=(dataset/"validation/replayed_states.jsonl").read_bytes()
    summary=json.loads((dataset/"validation/summary.json").read_text())
    assert summary["joined_results"] == 42 and summary["processed_frames"] == 42
    assert summary["raw_marker_corner_rms_px"]["count"] > 0
    for row in before.decode().splitlines():
        snapshot=json.loads(row)
        if not snapshot["state"]:continue
        path=result_dir/"frames"/(f'{int(snapshot["sequence"]):020}-{int(snapshot["timestamp_ns"]):020}.json')
        result=json.loads(path.read_text());result["tracker"]={"state":snapshot["state"]};path.write_text(json.dumps(result))
    run([binary,str(dataset),config,"--results",str(result_dir)])
    assert before == (dataset/"validation/replayed_states.jsonl").read_bytes()
    assert json.loads((dataset/"validation/summary.json").read_text())["recorded_state_replay_max_abs_error"]["max"] < 1e-7
    index = dataset/"frames.jsonl"
    lines = index.read_text().splitlines()
    changed = json.loads(lines[0]);changed["timestamp_ns"] = str(int(changed["timestamp_ns"])+1)
    index.write_text(json.dumps(changed)+"\n"+"\n".join(lines[1:])+"\n")
    assert "timestamp mismatch" in run([binary, str(dataset), config], False).stderr
    index.write_text(lines[0]+"\n"+lines[0]+"\n")
    assert "Duplicate frame" in run([binary, str(dataset), config], False).stderr
    index.write_text(lines[1]+"\n"+lines[0]+"\n")
    assert "Non-increasing" in run([binary, str(dataset), config], False).stderr
    # Sequence gaps and a paused simulation are valid, and must be labelled explicitly.
    index.write_text(lines[0]+"\n"+lines[2]+"\n")
    record = dataset/json.loads(lines[2])["record"]
    frame = json.loads(record.read_text());frame["simulation_dt_s"] = 0.
    record.write_text(json.dumps(frame))
    run([binary, str(dataset), config])
    summary = json.loads((dataset/"validation/summary.json").read_text())
    assert summary["sequence_gaps"] == 1 and summary["paused_frames"] == 1
print("P0 geometry, deterministic replay, exact timestamps, gaps and pause checks passed")
