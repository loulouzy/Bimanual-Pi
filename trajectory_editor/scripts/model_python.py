#!/usr/bin/env python3
"""Run with the shared model interpreter's -S flag; ignore stale remote .pth paths."""
from __future__ import annotations
from pathlib import Path
import os
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not sys.flags.no_site:
        raise SystemExit("Invoke model_python.py with python -S")
    if len(sys.argv) < 2:
        raise SystemExit("Missing target script")
    venv = Path(sys.executable).absolute().parents[1]
    packages = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if not packages.is_dir():
        raise SystemExit(f"Shared model dependencies missing: {packages}")
    # Use libraries read-only without processing .pth files pointing at offline SSHFS mounts.
    roots = [ROOT / "src", ROOT / "data_conversion/.deps", ROOT / "vendor/openpi/src",
             ROOT / "vendor/openpi/packages/openpi-client/src", packages]
    sys.path[:0] = [str(path) for path in roots]
    os.environ.setdefault("OPENPI_ROOT", str(ROOT / "vendor/openpi"))
    sys.argv = sys.argv[1:]
    target = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(target.parent))
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
