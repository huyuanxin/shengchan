"""配置加载：读取项目根目录的 ``config.yaml``，与内置默认值合并。

设计目标：
    1. **单一事实来源**：启动只读一个文件，所有模块从同一个 config 字典取值。
    2. **容错**：文件缺失、YAML 语法错误、字段缺失/类型错误时都用默认值兜底，
       并给出可读警告，绝不因配置问题导致程序启动失败。
    3. **显式覆盖**：UI 上的选择（设备、音源）在运行时覆盖文件里的对应值。

合并规则：先取 :data:`DEFAULTS`，再用 YAML 中的同名字段逐层覆盖。未知的
字段会被忽略，因此未来加配置项时旧文件依然可用。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# 项目根目录（本文件位于 <root>/src/config.py）
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"

# 内置默认值。键名与 config.yaml 一一对应；修改这里即修改程序默认行为。
DEFAULTS: dict[str, Any] = {
    "asr": {
        "model": "auto",              # auto -> device.py 的 PARAFORMER_LARGE
        "vad_model": "auto",          # auto -> asr_engine.DEFAULT_MODELS["vad"]
        "punctuation_model": "auto",  # auto -> DEFAULT_MODELS["punc"]
        "spk_model": "auto",          # auto -> CAM++；none 关闭说话人分离
        "device": "auto",             # auto | cpu | cuda | cuda:0 | mps
        "hub": "ms",                  # ms=ModelScope, hf=HuggingFace
        "disable_update": False,      # 跳过 FunASR 启动时的版本联网检查
    },
    "audio": {
        "sample_rate": 16000,
        "channels": 1,
        "chunk_ms": 200,
        "separate_tracks": True,
    },
    "voiceprint": {
        "path": "voiceprints.json",   # 相对路径按项目根目录解析
        "threshold": 0.5,             # 匹配注册姓名的余弦阈值
    },
    "speaker": {
        # 跨窗口判断「两句是否同一人」的余弦阈值。
        # 同一人通常 >0.6，不同人 <0.2；偏高会把同一人拆成多个，偏低会合并不同人。
        "threshold": 0.55,
        # 短于此长度(秒)的片段声纹不可靠：只做弱匹配，不据此新建/更新说话人。
        "min_reliable_seconds": 1.5,
        # 会议中识别到的新说话人是否自动入库（占位名，可在界面改名）。
        "auto_register": True,
    },
    "session": {
        "chunk_seconds": 6.0,         # 每次识别的窗口长度
        "overlap_seconds": 1.0,       # 相邻窗口重叠，防止切断词语
        "output_dir": "recordings",   # 录音输出目录（相对项目根目录）
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个字典：``override`` 的值覆盖 ``base``，嵌套字典逐层合并。"""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """加载配置：读取 YAML 并与默认值合并。

    Args:
        path: 配置文件路径；None 表示使用项目根目录的 ``config.yaml``。

    Returns:
        合并后的配置字典。文件不存在或损坏时返回内置默认值，并打印警告。

    Note:
        返回的字典是新建的可变对象，调用方可安全地临时覆盖（如 UI 改设备）。
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        print(f"[config] 配置文件不存在，使用默认值: {cfg_path}")
        return _deep_merge(DEFAULTS, {})

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        print(f"[config] YAML 解析失败，使用默认值: {exc}")
        return _deep_merge(DEFAULTS, {})
    except OSError as exc:  # pragma: no cover
        print(f"[config] 读取失败，使用默认值: {exc}")
        return _deep_merge(DEFAULTS, {})

    if not isinstance(raw, dict):
        print("[config] 配置根节点不是字典，使用默认值")
        return _deep_merge(DEFAULTS, {})

    # 只合并已知的一级节点，忽略未知字段
    known = {k: raw[k] for k in DEFAULTS if k in raw and isinstance(raw[k], dict)}
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        print(f"[config] 忽略未知配置节点: {', '.join(sorted(unknown))}")
    return _deep_merge(DEFAULTS, known)


def resolve_path(value: str | Path) -> Path:
    """把配置里的路径解析为绝对路径：相对路径按项目根目录解释。

    这样无论从哪个工作目录启动程序，录音、声纹库、模型缓存都落到项目内。
    """
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p
