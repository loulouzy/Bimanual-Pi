#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT_DIR"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/x1-inference-gui-${UID}.lock"
if ! flock -n 9; then
    notify-send 'Bimanual-π 推理控制台' '推理窗口已打开，请切换到已有窗口。' || true
    exit 0
fi
mkdir -p x1_inference/logs
export QT_AUTO_SCREEN_SCALE_FACTOR=1
PYTHON_BIN="$ROOT_DIR/x1_inference/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN=/usr/bin/python3
fi
exec "$PYTHON_BIN" -m x1_inference.gui "$@" >>x1_inference/logs/desktop.log 2>&1
