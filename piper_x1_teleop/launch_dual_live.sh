#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/piper-x1-live-${UID}.lock"
if ! flock -n 9; then
    if command -v notify-send >/dev/null 2>&1; then
        notify-send 'Piper-X1 控制面板' '控制窗口已打开，请先关闭原控制窗口。' || true
    fi
    exit 0
fi
mkdir -p logs
exec .venv/bin/python -m teleop.dual_live_gui "$@" >>logs/dual-live-desktop.log 2>&1
