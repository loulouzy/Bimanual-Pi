#!/usr/bin/env bash
# Default is read-only. Recovery must be selected explicitly.
set -euo pipefail
script_dir="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
exec /usr/bin/python3 "$script_dir/robot_scripts/sdk_recovery_cli.py" "$@"
