import importlib.util
import json
from pathlib import Path
import sys
import tempfile

spec = importlib.util.spec_from_file_location('audit', sys.argv[1])
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    (root / 'frames').mkdir()
    path = root / 'frames' / 'sample.json'
    sample = dict(flight_seconds=.2, launch_ns='1797328800123456789', hit_ns='1797328800323456789',
                  angle=[0, 0], muzzle_position=[0, 0, 0], inherited_velocity=[1, 0, 0],
                  projectile_speed=25, gravity=9.81, target_position=[5.2, 0, -.1962], residual_m=0)
    path.write_text(json.dumps({'gimbal': {'aim': [sample]}}))
    assert audit.validate(root)['samples'] == 1
    sample['target_position'][0] += .01
    path.write_text(json.dumps({'gimbal': {'aim': [sample]}}))
    try:
        audit.validate(root)
    except AssertionError:
        pass
    else:
        raise AssertionError('Corrupted target position must fail the ballistic replay audit')
