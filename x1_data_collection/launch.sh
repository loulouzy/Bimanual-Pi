#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT_DIR"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/bimanual-collection-${UID}.lock"
if ! flock -n 9; then
    notify-send 'Bimanual-π 双臂数据采集台' '采集窗口已打开，请切换到已有窗口。' || true
    exit 0
fi
mkdir -p x1_data_collection/logs
export QT_AUTO_SCREEN_SCALE_FACTOR=1
exec /usr/bin/python3 -m x1_data_collection.gui "$@" >>x1_data_collection/logs/desktop.log 2>&1
