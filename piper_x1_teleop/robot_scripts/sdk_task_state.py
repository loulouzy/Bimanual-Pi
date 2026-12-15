"""Jointly validate vendor task records and separately received SDK status."""
import time

SDK_STATUS_MAX_AGE_S = 1.5


class SdkStateNotReady(RuntimeError):
    """Task and SDK status may be between transitions; do not request a mode."""


def running_sdk(task):
    if (task['type'], task['status']) != (5, 3) or task['error_code'] not in (0, 4):
        return False
    sdk = task.get('sdk_status')
    # Preserve SDK-only legacy behavior for error-free records. Historical error
    # 4 always requires independent SDK RUNNING evidence, never just status=3.
    if sdk is None:
        return task['error_code'] == 0
    return sdk['status'] == 1 and not sdk['error_reason'].strip()


def check_task(task):
    if task['type'] not in (0, 5) and task['status'] != 1:
        raise RuntimeError(f'厂家其他控制任务尚未释放：{task}；未激活控制或执行归位')
    if task['type'] == 5 and task['status'] == 4 and not task['error_code']:
        raise RuntimeError('厂家SDK任务处于暂停状态；未重复启动任务')
    sdk = task.get('sdk_status')
    if sdk is not None and (sdk['status'] == 3 or sdk['error_reason'].strip()):
        raise RuntimeError(f'厂家SDK服务异常：{sdk}；未激活控制或执行归位')
    if task['type'] == 5 and task['status'] == 2 and task['error_code'] in (0, 4):
        raise SdkStateNotReady('厂家SDK任务正在初始化；等待真实运行状态，不重复启动')
    idle_history = (task['type'], task['status'], task['error_code']) == (0, 1, 4)
    running_history = (task['type'], task['status'], task['error_code']) == (5, 3, 4)
    if task['error_code'] and not idle_history:
        if running_history:
            if not running_sdk(task):
                raise SdkStateNotReady('任务保留错误码4，但尚未由新鲜SDK运行状态确认；不发送新命令')
        else:
            raise RuntimeError(f'厂家任务异常 type={task["type"]}, status={task["status"]}, '
                               f'error_code={task["error_code"]}；请先结束异常SDK会话；未执行归位')
    if sdk is not None:
        if task['type'] == 5 and task['status'] == 3 and not running_sdk(task):
            raise SdkStateNotReady('任务运行态与SDK实时状态尚不一致；不发送新命令')
        if task['type'] == 0 and sdk['status'] == 1:
            raise SdkStateNotReady('任务空闲但SDK仍在运行；等待真实状态一致，不重复启动')


def read_checked_task(read_task, *, after=0., timeout=3.):
    deadline = time.monotonic() + timeout
    while True:
        task = read_task(after=after, timeout=max(.01, deadline-time.monotonic()), include_sdk_status=True)
        try:
            check_task(task)
            return task
        except SdkStateNotReady as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError('SDK任务与实时状态未确认一致；未激活控制或执行归位，不重发模式请求') from exc
            time.sleep(.05)


def wait_sdk_idle(read_task, *, timeout=20., should_continue=lambda: True):
    """Observe the previous client's automatic exit before creating a new one.

    No heartbeat, mode request, task stop or recovery is sent here. A task being
    RUNNING is not proof that a previous auto-stop request has completed.
    """
    started = time.monotonic()
    deadline = started + timeout
    while True:
        if not should_continue():
            raise RuntimeError('SDK会话等待已取消；未建立控制心跳或发送模式请求')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('上一SDK会话尚未确认退出；未发送新模式请求，请检查厂家任务服务')
        task = read_task(after=started, timeout=min(3., remaining), include_sdk_status=True)
        if not should_continue():
            raise RuntimeError('SDK会话等待已取消；未建立控制心跳或发送模式请求')
        try:
            check_task(task)
        except SdkStateNotReady:
            pass
        sdk = task.get('sdk_status')
        if sdk is None:
            raise RuntimeError('缺少独立SDK实时状态；未建立新控制会话')
        if ((task['type'], task['status']) == (0, 1) and
                task['error_code'] in (0, 4) and sdk['status'] in (0, 2) and
                not sdk['error_reason'].strip()):
            return task
        time.sleep(min(.1, max(0., deadline-time.monotonic())))
