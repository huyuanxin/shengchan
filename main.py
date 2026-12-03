"""程序入口：在项目根目录执行 ``python main.py`` 即可启动声阐。

真正的应用初始化与事件循环在 :func:`src.ui.main` 中，这里只做一层薄封装。
"""
import sys

from src.ui import main

if __name__ == "__main__":
    sys.exit(main())
