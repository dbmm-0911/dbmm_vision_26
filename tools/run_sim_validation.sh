#!/usr/bin/env bash
# Linux launcher for the reproducible two-robot fixture. Does not change simulator/config.toml.
set -euo pipefail
validation_ekf_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
validation_sim_root="${1:-"$validation_ekf_root/../bevy_robomaster_simulator"}"
validation_sim_root="$(cd -- "$validation_sim_root" && pwd)"
validation_run_root="${2:-"$validation_ekf_root/build/sim-validation"}"
mkdir -p -- "$validation_run_root"
validation_run_root="$(cd -- "$validation_run_root" && pwd)"
cp -- "$validation_ekf_root/yaml/simulator_validation.toml" "$validation_run_root/config.toml"
export TALOS_VALIDATION_SCENE=1
export TALOS_RECORD_DIR="$validation_run_root/records"
export TALOS_RECORD_METADATA_ONLY=1
export TALOS_RECORD_EVERY=1
exec "$validation_ekf_root/tools/run_simulator.sh" "$validation_sim_root" "$validation_run_root"
