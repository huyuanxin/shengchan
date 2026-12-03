"""设备选择：优先 GPU（CUDA / Apple MPS），不可用时回退 CPU。

本模块是「硬件适配层」：应用的其余部分只关心一个解析后的设备字符串
（如 ``cuda:0`` / ``mps`` / ``cpu``）以及给界面显示的可读描述，不需要
知道底层是 NVIDIA、Apple 还是纯 CPU。

设计要点：
    1. ``auto`` 模式按 CUDA → MPS → CPU 的优先级自动选择。
    2. 用户显式指定的 GPU 若不可用，不报错，而是带原因回退到 CPU，
       保证程序在任何机器上都能启动。
    3. 所有推理代码（FunASR / CAM++）统一通过 ``DeviceInfo.device``
       拿到 torch 设备，避免各模块各自判断。
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
except ImportError:  # pragma: no cover - torch 是必需依赖；此处容错只为独立工具能导入
    torch = None  # type: ignore


@dataclass(frozen=True)
class DeviceInfo:
    """一次设备解析的结果。

    Attributes:
        requested: 用户请求值（``auto`` / ``cuda:0`` / ``mps`` / ``cpu``）。
        device: 解析后传给 torch / FunASR 的设备字符串。
        accelerator: 加速器类别，取值为 ``cuda`` / ``mps`` / ``cpu``。
        name: 面向用户的可读说明（用于界面提示）。
        available: 本机当前可用的加速器列表。
    """

    requested: str
    device: str
    accelerator: str  # "cuda" | "mps" | "cpu"
    name: str
    available: tuple[str, ...]


def available_devices() -> tuple[str, ...]:
    """探测本机可用的加速器，返回如 ``('cuda', 'cpu')`` 的元组。

    CPU 永远在列表中（兜底）；CUDA / MPS 仅在对应后端可用时加入。
    探测基于 PyTorch 的运行时状态，不依赖 nvidia-smi 等外部命令。
    """
    out: list[str] = []
    if torch is not None:
        if torch.cuda.is_available():
            out.append("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and getattr(mps, "is_available", lambda: False)():
            out.append("mps")
    out.append("cpu")
    return tuple(out)


def describe() -> str:
    """生成给界面显示的硬件摘要（可用后端 + 具体 GPU 型号）。"""
    parts = [f"可用: {', '.join(available_devices())}"]
    if torch is not None and torch.cuda.is_available():
        parts.append(f"CUDA: {torch.cuda.get_device_name(0)}")
    return " | ".join(parts)


def resolve_device(requested: str = "auto") -> DeviceInfo:
    """把用户请求解析为具体的 torch 设备。

    Args:
        requested: ``auto`` 或显式设备名（``cuda`` / ``cuda:1`` / ``mps`` / ``cpu``）。

    Returns:
        DeviceInfo: 解析结果。若显式请求的 GPU 不可用，``device`` 会回退为
        ``cpu``，并在 ``name`` 中写明回退原因。
    """
    avail = available_devices()
    req = (requested or "auto").strip().lower()

    if req == "auto":
        # 优先级：NVIDIA CUDA > Apple MPS > CPU
        if "cuda" in avail:
            device, accel = "cuda:0", "cuda"
        elif "mps" in avail:
            device, accel = "mps", "mps"
        else:
            device, accel = "cpu", "cpu"
        return DeviceInfo(req, device, accel, f"自动选择 → {device}", avail)

    # 显式 CUDA：解析可选的显卡编号（如 cuda:1），非法编号按 0 处理
    if req.startswith("cuda"):
        if "cuda" in avail:
            idx = req.split(":")[-1] if ":" in req else "0"
            if not idx.isdigit():
                idx = "0"
            return DeviceInfo(req, f"cuda:{idx}", "cuda", f"NVIDIA GPU (cuda:{idx})", avail)
        return DeviceInfo(req, "cpu", "cpu", "请求的 CUDA 不可用，已回退 CPU", avail)

    # 显式 Apple MPS
    if req == "mps":
        if "mps" in avail:
            return DeviceInfo(req, "mps", "mps", "Apple Silicon GPU (MPS)", avail)
        return DeviceInfo(req, "cpu", "cpu", "请求的 MPS 不可用，已回退 CPU", avail)

    # 其它字符串（含 "cpu"）一律按 CPU 处理
    return DeviceInfo(req, "cpu", "cpu", "CPU", avail)


# 已在 ModelScope 上验证存在的中文 Paraformer 大模型。此前用的 base 模型 id
# 已下线（404 record not found），故统一改用 large：CPU 也能跑，只是慢一些，
# 换来更稳定的识别质量与说话人分离效果。
PARAFORMER_LARGE = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"


def recommended_asr_model(device: str) -> str:
    """返回推荐的 FunASR ASR 模型 id。

    当前所有设备统一使用 :data:`PARAFORMER_LARGE`。参数 ``device`` 保留是为了
    将来可按硬件选择不同大小的模型（如 GPU 用 large、CPU 用轻量模型）。
    """
    return PARAFORMER_LARGE
