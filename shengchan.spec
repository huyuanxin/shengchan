# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：只打包程序，不含模型（安装包小）。

用法（在虚拟环境中）：
    pip install pyinstaller
    pyinstaller shengchan.spec

产物位于 dist/shengchan/。首次运行时程序会提示下载模型（约 1.16GB），
下载一次后永久离线使用，不再检查更新或联网。模型下载到 exe 同目录/models/。
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH)

# 把 FunASR / ModelScope 的数据文件与动态依赖一并收集
datas, binaries, hiddenimports = [], [], []
for pkg in ("funasr", "modelscope", "kaldi_native_fbank"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

# 注意：不打包 models/（模型首次运行时下载到 exe 同目录，体积更小）

# 配置文件
datas.append((str(ROOT / "config.yaml"), "."))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + [
        "sounddevice", "soundcard", "soundfile", "yaml",
        "torch", "funasr", "sklearn", "scipy", "numpy",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="声阐",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # 大模型不需要压缩，UPX 反而慢
    console=False,      # GUI 程序，不显示控制台
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="shengchan",
)
