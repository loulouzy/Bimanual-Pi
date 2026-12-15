"""Explicit, per-operation confirmation for mismatched or unknown lift telemetry."""
import math
import time
from x1_data_collection.lift import read_lift_snapshot


class LiftConfirmationRequired(RuntimeError):
    def __init__(self,report):
        self.report=report
        self.snapshot=report
        position=report.get('position_m')
        message=(f'升降高度 {position:.4f} m，与采集参考 {report["reference_m"]:.3f} m 相差 '
                 f'{abs(report["delta_m"])*1000:.1f} mm' if report['status']=='ok' else
                 '升降高度未知：'+report.get('error','读取失败'))
        super().__init__(message+'；请核对高度和场景后确认继续')


def check_lift(config,settings,approval=None):
    reference=float(settings.get('lift_reference_m',.304))
    tolerance=float(settings.get('lift_warning_tolerance_m',.005))
    if not math.isfinite(reference) or not 0<=reference<=.78 or not math.isfinite(tolerance) or not 0<tolerance<=.05:
        raise ValueError('升降参考高度或警告阈值无效')
    report=dict(read_lift_snapshot(config),reference_m=reference,tolerance_m=tolerance,
                confirmed=False)
    position=report.get('position_m');report['delta_m']=None if position is None else position-reference
    warning=report['status']!='ok' or abs(report['delta_m'])>tolerance+1e-9
    report['warning']=warning
    if not warning:return report
    # A confirmation applies to one fresh check on the same robot/threshold.
    valid=bool(approval and 0<=time.time_ns()-approval.get('read_at_ns',0)<=30e9 and
        approval.get('robot_address')==report.get('robot_address') and
        approval.get('reference_m')==reference and approval.get('tolerance_m')==tolerance and
        approval.get('status')==report['status'])
    if valid and report['status']=='ok':
        valid=abs(report['position_m']-approval['position_m'])<=.001
    if not valid:raise LiftConfirmationRequired(report)
    return dict(report,confirmed=True,confirmed_snapshot=approval)
