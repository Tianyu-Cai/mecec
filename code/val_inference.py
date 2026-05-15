from __future__ import annotations

import sys

from inference_main import main

"""
模块：val_inference.py
功能：便捷入口，用于直接以 `val` split 启动推理。
说明：该脚本仅作为 `inference_main.py` 的包装，自动添加 `--split val` 参数，
    便于在命令行或调试器中快速运行验证集推理。
"""


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--split" not in argv:
        argv = ["--split", "val", *argv]
    main(argv)
