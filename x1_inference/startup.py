"""Cancelable preparation ending with a no-motion dry inference."""
from pathlib import Path
import time

from .core import checkpoint_matches, contract
from .server import local_endpoint, listening


def prepare(controller, service, checkpoint, prompt, sides, cancelled, progress, lift_approval=None):
    began = time.monotonic()
    deadline = began + controller.settings['preparation_timeout_s']
    timings = {}

    def check():
        if cancelled.is_set():
            raise RuntimeError('已取消准备；不会进入实机执行')
        if time.monotonic() >= deadline:
            raise TimeoutError('准备超时，请查看设备与模型日志')

    def lap(name, since):
        timings[name] = time.monotonic() - since

    check()
    progress('准备：只读检查升降高度')
    controller.check_lift_height(lift_approval)
    check()
    local = local_endpoint(controller.settings['endpoint']) and controller.settings.get('service_mode', 'local') == 'local'
    if local and not checkpoint:
        raise ValueError('请选择待加载的 X1 检查点')
    if local:
        controller.settings['expected_checkpoint'] = str(Path(checkpoint).resolve())
    else:
        controller.settings.pop('expected_checkpoint', None)
    # Launch the (slow) model service first. start() only spawns the process, so the
    # camera connection below overlaps with import/load instead of waiting behind it.
    if local and not listening(controller.settings['endpoint']):
        snapshot = service.snapshot()
        if snapshot['alive'] and snapshot['checkpoint'] != str(Path(checkpoint).resolve()):
            raise ValueError('本窗口的模型服务加载了另一份权重，请先停止本地服务')
        if not snapshot['alive']:
            progress('1/4 启动模型服务（与相机连接并行）')
            service.start(controller.settings, checkpoint, cancelled)
    snapshot = service.snapshot()
    if local and snapshot['alive']:
        controller.settings['expected_server_instance'] = snapshot['instance']
    else:
        controller.settings.pop('expected_server_instance', None)
    check()
    step = time.monotonic()
    progress('1/4 连接三相机与 X1 状态')
    if not controller.source.connected:
        controller.source.connect()
    lap('camera', step)
    check()
    if controller.client is not None and not checkpoint_matches(controller.metadata,
                                                               controller.settings.get('expected_checkpoint')):
        raise ValueError('已连接的策略与所选权重不一致，请断开策略后重试')
    expected = controller.settings.get('expected_server_instance')
    if controller.client is not None and expected and controller.metadata.get('server_instance') != expected:
        raise ValueError('已连接的服务实例与本窗口启动的模型进程不一致')
    step = time.monotonic()
    camera_note = f'相机已就绪 {timings["camera"]:.1f} s · ' if timings['camera'] >= .05 else ''
    last_detail = None
    while controller.client is None:
        check()
        try:
            controller.connect_policy(cancelled=cancelled)
        except (OSError, TimeoutError):
            snapshot = service.snapshot()
            if not local or not snapshot['alive']:
                raise RuntimeError('策略服务不可用；' + snapshot['detail'])
            if snapshot['detail'] != last_detail:
                last_detail = snapshot['detail']
                progress('2/4 ' + camera_note + '模型：' + snapshot['detail'])
            cancelled.wait(.3)
    lap('model_wait', step)
    check()
    step = time.monotonic()
    progress('3/4 等待三相机与反馈持续就绪')
    dimension, side = contract(controller.metadata)
    stable_since = None
    while True:
        check()
        try:
            controller.source.observation(prompt, dimension, side)
            stable_since = stable_since or time.monotonic()
            if time.monotonic() - stable_since >= controller.settings['stable_observation_s']:
                break
        except ValueError as exc:
            stable_since = None
            progress('3/4 等待有效观测：' + str(exc))
        cancelled.wait(.1)
    lap('stable', step)
    check()
    step = time.monotonic()
    progress('4/4 单次干推理验证 · 不发送动作')
    controller.start(prompt, sides, live=False, once=True)
    while controller.thread.is_alive():
        try:
            check()
        except Exception:
            controller.pause()
            raise
        controller.thread.join(timeout=.05)
    check()
    if controller.error or controller.prediction is None:
        raise RuntimeError('干推理未通过：' + (controller.error or '没有有效策略结果'))
    lap('dry_run', step)
    total = time.monotonic() - began
    summary = (f'用时 {total:.1f} s（相机 {timings["camera"]:.1f} / 等待模型 {timings["model_wait"]:.1f} / '
               f'观测稳定 {timings["stable"]:.1f} / 干推理 {timings["dry_run"]:.1f}）')
    controller.log('准备阶段耗时', total_s=round(total, 3), **{key + '_s': round(value, 3) for key, value in timings.items()})
    progress('准备完成 · 干推理已通过，可以手动开始运行 · ' + summary)
