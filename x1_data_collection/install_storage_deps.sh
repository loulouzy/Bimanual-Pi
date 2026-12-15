#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_DEPS="${X1_COLLECTION_DEPENDENCIES:-$HOME/.local/share/x1-data-collection/python}"
exec /usr/bin/python3 -m pip install --target "$TASK_DEPS" --upgrade -r "$TASK_DIR/requirements-storage.txt"
