"""Bounded vendor task recovery. Never sends motion targets or starts SDK mode."""
import json
import math
import time

cancelled = lambda: False


def guard():
    if cancelled():
        raise RuntimeError('控制连接已中断或已取消；请求若已发送则结果未知，未继续操作或自动重发')


def emit(event, **data):
    print(json.dumps(dict(event=event, **data), ensure_ascii=False), flush=True)


def task_kind(task):
    if task['type'] == 0 and task['status'] == 1 and task['error_code'] in (0, 4):
        return 'idle'
    if task['type'] == 5 and task['status'] == 4 and task['error_code'] == 4:
        return 'failed_sdk'
    raise RuntimeError(f'任务不在允许恢复的状态，未抢占其他任务：{task}')


def require_safe(snapshot, recover_exception=False):
    state = snapshot['protection']
    if state['robot_state'] != 0 or state['error_msg'].strip():
        raise RuntimeError('机器人保护状态异常，停止处理：' + str(state))
    if snapshot['joint_motion_rad'] > .005:
        raise RuntimeError('双臂尚未静止，停止处理')
    # Ending a failed SDK task must remain possible without clearing hardware
    # faults. The optional global recovery is stricter because it may re-enable
    # controllers. Robot protection and stationary feedback are always required.
    monitor = snapshot['monitor']
    keys = ('safety_controller_info', 'left_arm', 'right_arm')
    if monitor.get('chassis_board', {}).get('emergency_stop'):
        raise RuntimeError('厂家监控报告急停，停止处理')
    if recover_exception:
        keys += ('chassis_board', 'head_board', 'body_board', 'fold_waist', 'left_gripper', 'right_gripper')
    for key in keys:
        part = monitor.get(key, {})
        if part.get('has_error') or part.get('emergency_stop'):
            raise RuntimeError('厂家硬件监控存在故障，未清除保护：' + key + ' ' + str(part))
    if recover_exception and monitor.get('has_error'):
        raise RuntimeError('厂家综合监控仍有故障，未自动清除异常；请查看诊断日志')


class RosIO:
    def __init__(self):
        import rclpy
        from protocol.srv import GetCurrentTaskInfo, TaskOperation, RecoverException
        from protocol.msg import SdkStatus, MonitorInfo
        from x2robot_msgs.msg import RobotArmState
        from sensor_msgs.msg import JointState
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rosidl_runtime_py.convert import message_to_ordereddict
        self.rclpy, self.convert = rclpy, message_to_ordereddict
        self.types = (GetCurrentTaskInfo, TaskOperation, RecoverException)
        rclpy.init()
        self.node = rclpy.create_node('x1_sdk_recovery_' + str(__import__('os').getpid()))
        self.seen, self.joints = {}, {'left': [], 'right': []}
        def save(key, msg):
            self.seen[key] = (self.convert(msg), time.monotonic())
        self.subs = [
            self.node.create_subscription(RobotArmState, '/robot_state', lambda m: save('protection', m), 10),
            self.node.create_subscription(MonitorInfo, '/application/monitor_info', lambda m: save('monitor', m), 10),
        ]
        # This deployment offers VOLATILE durability and emits state changes,
        # so a new subscriber cannot assume that it receives the previous state.
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subs.append(self.node.create_subscription(SdkStatus, '/sdk/status', lambda m: save('sdk', m), qos))
        for side in self.joints:
            self.subs.append(self.node.create_subscription(JointState, f'/{side}_arm/joint_states',
                lambda m, s=side: self.save_joints(s, m),
                QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)))
        self.clients = [self.node.create_client(t, name) for t, name in zip(self.types, (
            '/application/request/get_current_task_info', '/application/request/task_operation',
            '/application/recover_exception'))]

    def save_joints(self, side, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = (self.node.get_clock().now().nanoseconds - stamp) / 1e9
        if not 0 <= age < .5 or list(msg.name) != [f'{side}_arm_joint{i}' for i in range(1, 7)]:
            return
        if len(msg.position) != 6 or not all(math.isfinite(x) for x in msg.position):
            return
        rows = self.joints[side]
        if rows and stamp <= rows[-1][2]:
            return
        now = time.monotonic()
        rows.append((now, list(msg.position), stamp))
        self.joints[side] = [r for r in rows if now - r[0] < 1.5]

    def spin(self, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            guard()
            self.rclpy.spin_once(self.node, timeout_sec=min(.05, max(0, deadline-time.monotonic())))

    def call(self, index, request, timeout=3):
        client = self.clients[index]
        if not client.wait_for_service(timeout_sec=3):
            raise RuntimeError('厂家服务不可用：' + client.srv_name)
        guard()
        future = client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            self.spin(.05)
        if not future.done():
            future.cancel()
            raise RuntimeError('厂家服务回执超时，执行结果未知；不自动重发：' + client.srv_name)
        return future.result()

    def snapshot(self):
        deadline = time.monotonic() + 6
        while True:
            self.spin(.1)
            now = time.monotonic()
            fresh = all(k in self.seen and now-self.seen[k][1] < .5 for k in ('protection', 'monitor'))
            fresh = fresh and 'sdk' in self.seen and now-self.seen['sdk'][1] < 3
            fresh = fresh and all(len(r) >= 2 and now-r[-1][0] < .5 and r[-1][0]-r[0][0] > .7
                                  for r in self.joints.values())
            if fresh:
                break
            if now >= deadline:
                raise RuntimeError('保护、厂家监控、SDK状态或真实关节反馈缺失／过期；未继续操作')
        task = self.call(0, self.types[0].Request()).task_info
        now = time.monotonic()
        if any(now-self.seen[k][1] >= .5 for k in ('protection', 'monitor')) or any(
                now-rows[-1][0] >= .5 for rows in self.joints.values()):
            raise RuntimeError('查询任务后真实反馈已过期；未操作任务')
        monitor = self.seen['monitor'][0]
        motion = max(abs(q-rows[0][1][i]) for rows in self.joints.values()
                     for _, qs, _ in rows for i, q in enumerate(qs))
        return dict(task={k: int(getattr(task, k)) for k in ('type', 'status', 'error_code')},
                    protection=self.seen['protection'][0], monitor=monitor,
                    sdk=self.seen.get('sdk', (None, 0))[0], joint_motion_rad=motion,
                    joints={s: rows[-1][1] for s, rows in self.joints.items()})

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def recover(io, execute=False, recover_exception=False, prepare_restart=False):
    before = io.snapshot()
    emit('before', snapshot=before)
    if not execute:
        return before
    require_safe(before)
    kind = task_kind(before['task'])
    if kind == 'failed_sdk':
        current = io.snapshot()
        require_safe(current)
        if task_kind(current['task']) != kind:
            raise RuntimeError('任务发生变化，取消停止请求')
        guard()
        emit('stop_sdk_once')
        response = io.call(1, io.types[1].Request(operation_type=2, task_type=5, is_from_remote=False), 12)
        emit('stop_response', res=response.res, error_code=response.error_code)
        if not response.res:
            raise RuntimeError('厂家拒绝停止 SDK；未重试')
        deadline = time.monotonic() + 6
        while True:
            current = io.snapshot()
            require_safe(current)
            if task_kind(current['task']) == 'idle':
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('SDK任务释放未确认，未重发')
        emit('task_released', snapshot=current)
    if recover_exception:
        current = io.snapshot()
        require_safe(current, recover_exception=True)
        if task_kind(current['task']) != 'idle':
            raise RuntimeError('厂家尚未空闲，取消恢复异常')
        guard()
        emit('recover_exception_once')
        response = io.call(2, io.types[2].Request(), 15)
        emit('recover_response', res=response.res, error_code=response.error_code)
        if not response.res:
            raise RuntimeError('厂家拒绝恢复异常，未重试或清除底层保护')
        io.spin(1)
    after = io.snapshot()
    require_safe(after)
    if task_kind(after['task']) != 'idle':
        raise RuntimeError('恢复后未处于空闲状态')
    emit('after', snapshot=after)
    if after['sdk'] is None:
        raise RuntimeError('SDK状态未收到；任务释放不等于SDK服务已恢复')
    if after['sdk']['status'] == 3:
        if prepare_restart:
            emit('restart_eligible', message='任务已释放且SDK仍为ERROR，允许仅重启SDK服务一次')
            return after
        raise RuntimeError('任务已释放，但SDK服务仍报告ERROR；需要进一步处理SDK服务')
    if after['sdk']['status'] not in (0, 2):
        raise RuntimeError('SDK服务仍在运行，未确认保持停止')
    emit('idle_verified', message='任务空闲且SDK未运行；未启动SDK、归位或遥操。历史任务错误码可能保留。')
    return after


def main():
    import argparse
    import signal
    import sys
    import threading
    global cancelled
    parser = argparse.ArgumentParser()
    parser.add_argument('--recover', action='store_true')
    parser.add_argument('--recover-exception', action='store_true')
    parser.add_argument('--prepare-restart', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--lease', action='store_true')
    args = parser.parse_args()
    stop = threading.Event()
    last = [time.monotonic()]
    if args.lease:
        def heartbeat():
            try:
                for line in sys.stdin:
                    if line.strip() == 'alive':
                        last[0] = time.monotonic()
            finally:
                stop.set()
        threading.Thread(target=heartbeat, daemon=True).start()
    cancelled = lambda: stop.is_set() or (args.lease and time.monotonic()-last[0] > 5)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if json.load(open('/opt/xr/config/device_config.json')).get('model') != 'ex001':
        raise RuntimeError('脚本仅核对过EX001，拒绝操作其他机型')
    io = RosIO()
    try:
        if args.verify:
            snap = io.snapshot()
            emit('verify', snapshot=snap)
            require_safe(snap)
            if task_kind(snap['task']) != 'idle' or snap['sdk']['status'] not in (0, 2):
                raise RuntimeError('重启后未确认任务空闲及SDK停止，未恢复运动')
            emit('idle_verified', message='SDK错误状态已解除，任务空闲；未启动SDK、归位或遥操')
        else:
            result = recover(io, execute=args.recover, recover_exception=args.recover_exception,
                             prepare_restart=args.prepare_restart)
            if args.prepare_restart and result['sdk']['status'] == 3:
                return 42
    finally:
        io.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        emit('failed', message=str(exc))
        raise SystemExit(1)
