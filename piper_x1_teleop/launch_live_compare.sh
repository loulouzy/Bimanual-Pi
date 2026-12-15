#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Repeated desktop clicks must not create competing control windows.
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/piper-x1-live-${UID}.lock"
if ! flock -n 9; then
    if command -v notify-send >/dev/null 2>&1; then
        notify-send 'Piper-X1 控制面板' '控制窗口已打开，请使用现有窗口。' || true
    fi
    exit 0
fi

mkdir -p logs
# This entry connects read-only. Only the GUI's Start button requests motion.
exec .venv/bin/python start_live_compare.py --side left --mode ruckig "$@" >>logs/desktop-launch.log 2>&1
