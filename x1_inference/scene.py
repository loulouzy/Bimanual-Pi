"""Reference first-frame overlay, for human scene alignment only."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets as W
from x1_data_collection.storage import EpisodeReader
from .initial_pose import POSES,profile_for_task


def reference_frame(prompt):
    name,profile=profile_for_task(prompt)
    dataset=Path(json.loads(POSES.read_text())['dataset'])
    episode=profile['episode_index']
    path=dataset/'videos'/f'chunk-{episode//1000:03d}'/'observation.images.front'/f'episode_{episode:06d}.mp4'
    meta=dict(episode_index=episode,path=str(path),frame_index=0,prompt=profile['prompt'],
              selection='同任务起始关节姿态的代表性实际片段（medoid），不是多帧平均图')
    # Prefer the exact native source image behind the converted training frame.
    conversion=dataset/'x1_editor_conversion.json'
    if conversion.exists():
        mapping=next((e for e in json.loads(conversion.read_text())['episodes'] if e['episode_index']==episode),None)
        if mapping:
            try:
                with EpisodeReader(mapping['source']) as reader:
                    row=next(r for r in reader.rows() if r['timestamp_ns']==mapping['first_timestamp_ns'])
                    payload=reader.image_bytes(row['images']['head'])
                frame=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
                if frame is None:raise ValueError('示教原图解码失败')
                return frame,dict(meta,path=str(Path(mapping['source'])/row['images']['head']),pixels='native')
            except (OSError,ValueError,KeyError,StopIteration):pass
    cap=cv2.VideoCapture(str(path))
    try:ok,frame=cap.read()
    finally:cap.release()
    if not ok:raise ValueError('无法读取示教头部首帧：'+str(path))
    return frame,dict(meta,pixels='training_letterbox_224')


def letterbox(frame,size=224):
    h,w=frame.shape[:2];scale=min(size/h,size/w)
    scaled=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
    out=np.zeros((size,size,3),np.uint8);h,w=scaled.shape[:2]
    out[(size-h)//2:(size-h)//2+h,(size-w)//2:(size-w)//2+w]=scaled
    return out


def overlay(reference,live,alpha):
    if reference.shape[:2]!=live.shape[:2]:raise ValueError('参考与实时画面分辨率不同，无法直接对齐；请使用采集相机分辨率')
    return cv2.addWeighted(reference,alpha,live,1-alpha,0)


def pixmap(frame):
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
    return QtGui.QPixmap.fromImage(QtGui.QImage(rgb.data,w,h,rgb.strides[0],QtGui.QImage.Format_RGB888).copy())


class SceneDialog(W.QDialog):
    def __init__(self,source,prompt,parent=None):
        super().__init__(parent);self.source=source
        self.reference,self.meta=reference_frame(prompt)
        self.setWindowTitle('对比示教 / 场景对齐');self.resize(1200,620)
        layout=W.QVBoxLayout(self)
        layout.addWidget(W.QLabel(f"任务：{prompt} · 示教 episode_{self.meta['episode_index']:06d} 首帧"))
        hint=W.QLabel('先核对升降为采集高度，再对齐桌子、托盘和杯子。叠加仅辅助人工摆放；不会调整相机、关节或升降。')
        hint.setWordWrap(True);layout.addWidget(hint)
        row=W.QHBoxLayout();self.views=[]
        for title in ['示教头部首帧','实时头部画面','半透明叠加']:
            column=W.QVBoxLayout();column.addWidget(W.QLabel(title));label=W.QLabel();label.setMinimumSize(220,250)
            label.setAlignment(QtCore.Qt.AlignCenter);column.addWidget(label,1);row.addLayout(column);self.views.append(label)
        layout.addLayout(row,1)
        self.status=W.QLabel();layout.addWidget(self.status)
        self.alpha=W.QSlider(QtCore.Qt.Horizontal);self.alpha.setRange(0,100);self.alpha.setValue(50)
        layout.addWidget(W.QLabel('示教图像透明度（0% 为实时画面，100% 为示教）'));layout.addWidget(self.alpha)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(100)
        self.refresh()
    def show_frame(self,label,frame):
        label.setPixmap(pixmap(frame).scaled(label.size(),QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))
    def refresh(self):
        self.show_frame(self.views[0],self.reference)
        with self.source.store.lock:
            samples=self.source.store.history.get('camera/head',())
            latest=samples[-1] if samples else None
        try:
            if not latest or not self.source.connected:raise ValueError('等待头部相机连接')
            meta,payload=latest;age=(time.time_ns()-meta['aligned_timestamp_ns'])/1e9
            if not 0<=age<=self.source.config['camera_max_age_s']:raise ValueError(f'头部画面已过期（{age:.2f} s）')
            live=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
            if live is None:raise ValueError('实时画面解码失败')
            if self.meta["pixels"]=="training_letterbox_224":live=letterbox(live)
            self.show_frame(self.views[1],live)
            self.show_frame(self.views[2],overlay(self.reference,live,self.alpha.value()/100))
            pixels='原始分辨率' if self.meta['pixels']=='native' else '训练分辨率 224×224'
            self.status.setText(f'头部画面年龄 {age*1000:.0f} ms · {pixels} · 不自动配准')
        except ValueError as exc:
            self.views[2].clear();self.views[2].setText(str(exc));self.status.setText(str(exc))
