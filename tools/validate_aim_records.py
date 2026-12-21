#!/usr/bin/env python3
"""Independent vacuum-trajectory audit of recorded angular references (not hit truth)."""
import argparse
import json
import math
from pathlib import Path


def validate(root, tolerance=.001):
    count = 0
    max_error = 0.0
    for path in sorted((Path(root) / 'frames').glob('*.json')):
        frame = json.loads(path.read_text())
        for sample in frame.get('gimbal', {}).get('aim', []):
            t = sample['flight_seconds']
            if t == 0:  # Explicit direct-sight reference, ballistics disabled.
                continue
            assert math.isfinite(t) and t > 0, f'{path}: invalid flight time'
            launch, hit = int(sample['launch_ns']), int(sample['hit_ns'])
            assert abs((hit-launch)*1e-9-t) <= 1e-9, f'{path}: hit timestamp mismatch'
            yaw, pitch = sample['angle']
            direction = (math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), math.sin(pitch))
            landed = [sample['muzzle_position'][i] + (sample['projectile_speed']*direction[i]
                      + sample['inherited_velocity'][i])*t - (0.5*sample['gravity']*t*t if i == 2 else 0)
                      for i in range(3)]
            error = math.dist(landed, sample['target_position'])
            assert math.isfinite(error) and error <= tolerance, f'{path}: trajectory error {error} m'
            assert abs(error-sample['residual_m']) <= tolerance, f'{path}: residual mismatch'
            count += 1
            max_error = max(max_error, error)
    assert count, 'No ballistic reference samples found'
    return {'samples': count, 'max_trajectory_error_m': max_error}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--tolerance-m', type=float, default=.001)
    args = parser.parse_args()
    print(json.dumps(validate(args.session, args.tolerance_m), indent=2))
