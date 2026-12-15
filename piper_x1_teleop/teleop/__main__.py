from __future__ import annotations
import argparse
from pathlib import Path
import tkinter as tk
from .config import load_config
from .gui import App


def main():
    parser = argparse.ArgumentParser(description='Piper → Quanta X1 单臂遥操作')
    parser.add_argument('--config', type=Path, help='本地 JSON 配置文件')
    parser.add_argument('--demo', action='store_true', help='使用模拟设备，不访问真实硬件')
    parser.add_argument('--mujoco-demo', action='store_true', help='模拟主臂输入，使用 MuJoCo 仿真执行')
    args = parser.parse_args()
    config = load_config(args.config)
    root = tk.Tk()
    App(root, config, demo=args.demo or args.mujoco_demo, default_mujoco=args.mujoco_demo)
    root.mainloop()


if __name__ == '__main__':
    main()
