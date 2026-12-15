"""Shared lift telemetry. Reading creates no heartbeat, mode change or motion RPC."""
import json
import math
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
REFERENCE_M=.304


def collection_robot_config(config,config_path=None):
    path=Path(config_path or Path(__file__).with_name('config.json'))
    dual_path=(path.parent/config['teleop_config']).resolve()
    dual=json.loads(dual_path.read_text())
    return json.loads((dual_path.parent/dual['base_config']).read_text())


def validate_height(value):
    value=float(value)
    if not math.isfinite(value) or not -.005<=value<=.785:
        raise ValueError('升降高度反馈无效或超出 X1 范围')
    return value


def read_lift_snapshot(config):
    """Bounded SDK subprocess keeps optional SDK imports out of the GUI env."""
    began=time.time_ns()
    try:
        result=subprocess.run([str(ROOT/'piper_x1_teleop/.venv/bin/python'),'-m',
            'x1_data_collection.lift_worker',config['robot_address']],cwd=ROOT,
            capture_output=True,text=True,timeout=4,check=True)
        data=json.loads(result.stdout)
        return dict(status='ok',position_m=validate_height(data['position_m']),
                    read_started_ns=began,read_at_ns=data['read_at_ns'],source='SDK get_lift_position',
                    robot_address=config['robot_address'])
    except Exception as exc:
        detail=str(exc)
        diagnostics=None
        if isinstance(exc,subprocess.CalledProcessError) and exc.stderr:
            diagnostics=exc.stderr[-2000:]
            lines=[line.strip() for line in exc.stderr.splitlines() if 'status =' in line or 'details =' in line]
            detail='SDK 读取失败：'+'; '.join(lines) if lines else exc.stderr.strip().splitlines()[-1][:300]
        return dict(status='unknown',position_m=None,read_started_ns=began,read_at_ns=time.time_ns(),
                    source='SDK get_lift_position',error=detail,diagnostics=diagnostics,robot_address=config.get('robot_address'))


def collection_lift_snapshot(config,config_path=None):
    try:return read_lift_snapshot(collection_robot_config(config,config_path))
    except Exception as exc:
        return dict(status='unknown',position_m=None,read_at_ns=time.time_ns(),error=str(exc))
