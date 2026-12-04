"""本地模型管理：启动校验 → 缺失时下载一次 → 之后永久离线使用。

设计目标：
    1. **安装包不含模型**（体积小）。首次运行校验，缺失就提示下载。
    2. 下载只做一次，之后运行**零网络、零检查**：直接用本地路径加载，
       不查更新、不拉文件清单。
    3. 本地路径传给 FunASR AutoModel（hub='ms' 且路径存在时它跳过下载）。

下载后的目录布局（ModelScope 缓存标准，与 snapshot_download 一致）:
    <models_root>/models/<把 '/' 换成 '--' 的 id>/snapshots/master/
        ├── configuration.json   ← 完整性标志
        ├── config.yaml
        └── model.pt / campplus_cn_common.bin

models_root 位置：
    - 源码运行：<项目根>/models
    - 打包运行：可执行文件同目录/models（可写、便携）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

# 源码运行：数据目录 = 项目根；打包运行：数据目录 = exe 所在目录（可写）
if getattr(sys, "frozen", False):
    DATA_ROOT = Path(sys.executable).resolve().parent
else:
    DATA_ROOT = Path(__file__).resolve().parent.parent

MODELS_ROOT = DATA_ROOT / "models" / "models"   # snapshot_download 的 cache_dir 父级
CACHE_DIR = DATA_ROOT / "models"                # 传给 modelscope 的 cache_dir

# 本程序使用的模型
# ASR / VAD / 标点用本地路径加载；声纹模型用 id（FunASR 注册表 key，
# 它内部解析到本地缓存；ERes2NetV2 的 configuration.json type 与注册表 key
# 不一致，直接传本地路径会报 not registered，故必须传 id）。
REQUIRED_MODELS = (
    "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",  # ASR
    "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",                            # VAD
    "iic/punc_ct-transformer_cn-en-common-vocab471067-large",                 # 标点 large
    "iic/speech_eres2netv2_sv_zh-cn_16k-common",                               # 声纹 ERes2NetV2
)

# 声纹模型标识（写入声纹库，用于检测库与模型是否匹配）
SPK_MODEL_ID = "iic/speech_eres2netv2_sv_zh-cn_16k-common"
# 旧的声纹模型（旧库仍可用它，但需要单独配置）
LEGACY_SPK_MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"

# 下载进度回调：fn(当前序号, 总数, 模型id, 状态文本)
ProgressCb = Callable[[int, int, str, str], None]


def enable_offline() -> None:
    """设置环境变量，避免任何库在模型加载阶段联网。

    注意：只在**下载完成之后**调用。下载函数不会调用它；若已调用，
    下载前可用 :func:`disable_offline` 临时恢复。
    """
    os.environ["MODELSCOPE_CACHE"] = str(CACHE_DIR)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def disable_offline() -> None:
    """恢复联网（下载前调用），清除 enable_offline 设置的离线开关。"""
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MODELSCOPE_OFFLINE"):
        os.environ.pop(key, None)


def model_dir(model_id: str) -> Path | None:
    """返回模型 id 对应的本地快照目录；不存在返回 None。

    兼容 ModelScope 标准布局和直接放置的目录。
    """
    encoded = model_id.replace("/", "--")
    candidates = [
        MODELS_ROOT / encoded / "snapshots" / "master",
        MODELS_ROOT / encoded / "master",
        MODELS_ROOT / encoded,
        CACHE_DIR / encoded,
    ]
    for p in candidates:
        if p.is_dir() and (p / "configuration.json").exists():
            return p
    return None


def is_complete(model_id: str) -> bool:
    """检查模型是否已在本地（以 configuration.json 为完整性标志）。"""
    return model_dir(model_id) is not None


def check_all() -> list[str]:
    """返回缺失的模型 id 列表；全部就绪返回空列表。"""
    return [m for m in REQUIRED_MODELS if not is_complete(m)]


def require_local(model_id: str) -> Path:
    """把模型 id 解析为本地路径；缺失时抛错（不自动联网）。

    Args:
        model_id: ModelScope 模型 id，或已是含 configuration.json 的目录。

    Returns:
        本地快照目录绝对路径。

    Raises:
        FileNotFoundError: 本地模型不存在。
    """
    p = Path(model_id)
    if p.is_dir() and (p / "configuration.json").exists():
        return p
    local = model_dir(model_id)
    if local is None:
        raise FileNotFoundError(
            f"本地模型缺失: {model_id}\n"
            f"请点击界面上的「下载模型」按钮完成一次性下载。"
        )
    return local


def download_all(progress: ProgressCb | None = None) -> list[str]:
    """下载所有缺失的模型（一次性联网），返回下载到的本地目录列表。

    使用 ModelScope 的 snapshot_download，下载结果直接落在
    :data:`CACHE_DIR`，与 :func:`model_dir` 的查找路径一致。

    Args:
        progress: 可选回调 ``fn(index, total, model_id, status)``。

    Returns:
        每个模型的本地目录路径列表。

    Raises:
        RuntimeError: modelscope 不可用或下载失败。
    """
    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise RuntimeError("未安装 modelscope，请先 pip install -r requirements.txt") from exc

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    total = len(REQUIRED_MODELS)
    downloaded: list[str] = []
    for i, model_id in enumerate(REQUIRED_MODELS, start=1):
        if progress:
            progress(i, total, model_id, "准备下载…")
        try:
            path = snapshot_download(
                model_id,
                cache_dir=str(CACHE_DIR),
                revision="master",
            )
            downloaded.append(str(path))
            if progress:
                progress(i, total, model_id, "完成")
        except Exception as exc:  # noqa: BLE001
            if progress:
                progress(i, total, model_id, f"失败: {exc}")
            raise RuntimeError(f"下载模型失败: {model_id}\n{exc}") from exc
    return downloaded


def resolve_models_config(config: dict[str, Any]) -> dict[str, Any]:
    """把配置里的模型 id 解析为本地路径，注入离线参数。

    调用前须确保模型已下载（用 :func:`check_all` 校验），否则 require_local 抛错。
    """
    asr = dict(config.get("asr", {}))
    mapping = {
        "model": asr.get("model") or REQUIRED_MODELS[0],
        "vad_model": asr.get("vad_model") or REQUIRED_MODELS[1],
        "punc_model": asr.get("punctuation_model") or REQUIRED_MODELS[2],
        "spk_model": asr.get("spk_model") or REQUIRED_MODELS[3],
    }
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        if value in ("auto", "", None):
            idx = {"model": 0, "vad_model": 1, "punc_model": 2, "spk_model": 3}[key]
            value = REQUIRED_MODELS[idx]
        if value in ("none", False):
            continue
        if key == "spk_model":
            # 声纹模型必须传 id（FunASR 注册表 key），传本地路径会报 not registered
            out[key] = value
        else:
            out[key] = str(require_local(value))
    # hub 保持 ms：FunASR 遇到存在的本地路径会跳过下载、直接读配置
    out["hub"] = "ms"
    out["disable_update"] = True
    return out
