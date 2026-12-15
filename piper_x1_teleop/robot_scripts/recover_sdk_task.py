#!/usr/bin/env python3
"""End only a failed SDK task through vendor ROS; no motion or fault reset."""
import argparse
import json
import sys
import signal
import threading
import time
from native_home import RosTransport


class RecoverSdkTask:
    def __init__(self, io, cancelled=lambda:False, emit=print, clock=time.monotonic):
        self.io,self.cancelled,self.emit,self.clock=io,cancelled,emit,clock

    def run(self,execute=False):
        snapshot=self.io.snapshot()
        task=snapshot['task']
        self.emit('厂家当前任务：'+str(task))
        if not execute:return '只读检查结束，未发送任务操作'
        if self.cancelled():return '已取消，未请求结束任务'
        if task['type']==0 and task['status']==1 and task['error_code'] in (0,4):
            return '厂家已空闲；上次任务错误码可能保留，无需重复结束SDK会话，保持停止'
        if task['type']!=5 or task['error_code']!=4:
            raise RuntimeError('当前不是预期的异常SDK任务（type=5,error_code=4），未操作其他任务')
        self.io.require_services()
        # Refresh after service discovery, immediately before the only write.
        task=self.io.snapshot()['task']
        if self.cancelled():return '已取消，未请求结束任务'
        if task['type']!=5 or task['error_code']!=4:raise RuntimeError('厂家任务已变化，未发送停止请求')
        self.emit('请求结束异常SDK会话一次；等待厂家回执及真实任务状态，不执行归位。')
        response=self.io.stop_sdk()
        deadline=self.clock()+12
        while not response.done() and self.clock()<deadline:self.io.spin(.05)
        if not response.done():raise RuntimeError('结束SDK会话回执超时，结果未知；不自动重发，请检查厂家状态')
        result=response.result()
        if not result.res:raise RuntimeError(f'厂家拒绝结束SDK会话，error_code={result.error_code}；不自动清错或重启')
        self.emit('厂家已接受结束SDK会话，等待任务释放；不清除历史错误码。')
        deadline=self.clock()+5
        while self.clock()<deadline:
            self.io.spin(.05)
            task=self.io.snapshot()['task']
            if (task['type']==0 and task['status']==1 and task['error_code'] in (0,4)) or (
                    task['type']==5 and task['status']==1 and not task['error_code']):
                return '异常SDK会话已结束，厂家空闲；保持停止，归位需手动点击'
            if task['type'] not in (0,5):raise RuntimeError('厂家已出现其他任务，请在原控制端确认；未继续操作')
        raise RuntimeError(f'SDK会话结束状态未确认：{task}；不自动重发或开始归位')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();cancelled=threading.Event();last=[time.monotonic()]
    if json.load(open('/opt/xr/config/device_config.json')).get('model')!='ex001':raise RuntimeError('未核对的机型，未操作任务')
    def consume():
        try:
            for line in sys.stdin:
                if line.strip()=='alive':last[0]=time.monotonic()
                elif line.strip()=='cancel':cancelled.set()
        finally:cancelled.set()
    if args.execute:threading.Thread(target=consume,daemon=True).start()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:cancelled.set())
    io=RosTransport()
    try:print(RecoverSdkTask(io,lambda:cancelled.is_set() or (args.execute and time.monotonic()-last[0]>5),emit=lambda s:print(s,flush=True)).run(args.execute),flush=True)
    finally:io.close()

if __name__=='__main__':
    try:main()
    except Exception as exc:print('SDK会话恢复失败：'+str(exc),flush=True);raise SystemExit(1)
