#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_PYTHON="${BIMANUAL_EDITOR_PYTHON:-$TASK_ROOT/.venv-harness-client/bin/python}"
export PYTHONPATH="$TASK_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# Deliberately no ROS setup, CAN configuration, model server or actuator process.
exec "$TASK_PYTHON" "$TASK_ROOT/gui/feedback_editor.py" "$@"
