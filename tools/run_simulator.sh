#!/usr/bin/env bash
# Launch the simulator from its own map directory or a supplied scene.
set -euo pipefail
ekf_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
sim_root="$(cd -- "${1:-"$ekf_root/../bevy_robomaster_simulator"}" && pwd)"
cd -- "${2:-"$sim_root"}"
export BEVY_ASSET_ROOT="$sim_root"
export LD_LIBRARY_PATH="$sim_root/target/debug:$(rustc --print target-libdir)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Pre-config Talos binaries only read the environment variable.
if [[ ! -v TALOS_ALLOW_FIRE ]]; then
    TALOS_ALLOW_FIRE="$(python3 - <<'PY'
import tomllib
with open("config.toml", "rb") as scene:
    value = tomllib.load(scene).get("talos_allow_fire", True)
if not isinstance(value, bool):
    raise SystemExit("talos_allow_fire must be a boolean")
print(int(value))
PY
)"
    export TALOS_ALLOW_FIRE
fi
exec "$sim_root/target/debug/daedalus"
