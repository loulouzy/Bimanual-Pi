#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
mkdir -p x1_data_collection/logs
exec /usr/bin/python3 -m x1_data_collection.trajectory_editor "$@" >> x1_data_collection/logs/trajectory_editor.log 2>&1
