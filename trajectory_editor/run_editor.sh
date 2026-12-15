#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_PYTHON="${BIMANUAL_EDITOR_PYTHON:-$TASK_ROOT/.venv/bin/python}"
export BIMANUAL_EDITOR_PYTHON="$TASK_PYTHON"
export BIMANUAL_PI_MODEL_PYTHON="$TASK_PYTHON"
exec /bin/bash "$TASK_ROOT/gui/run_feedback_editor.sh" "$@"
