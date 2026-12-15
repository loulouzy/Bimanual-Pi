#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT_DIR"
exec "$ROOT_DIR/piper_x1_teleop/.venv/bin/python" -m x1_inference.initial_pose "$@"
