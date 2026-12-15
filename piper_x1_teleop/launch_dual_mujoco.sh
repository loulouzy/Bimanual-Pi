#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${TELEOP_PYTHON:-.venv/bin/python}" -m teleop.dual_gui "$@"
