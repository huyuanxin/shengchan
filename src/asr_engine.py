"""FunASR 推理封装：语音识别 + 标点 + 逐句声纹 + 跨窗口说话人追踪。

底层用 FunASR 的 ``AutoModel`` 装配四个模型：
    - ``model``：ASR（Paraformer-large，中文）
    - ``vad_model``：端点检测（FSMN-VAD）
    - ``punc_model``：标点（CT-Transformer）
    - ``spk_model``：声纹提取（CAM++）

为何自己实现说话人分离（重要）：
    FunASR 的 CAM++ 聚类后端在「片段数 < 20」时硬编码把所有片段标成说话人
    0（cluster_backend.py 的 ``if X.shape[0] < 20: return zeros``）。我们的
    识别窗口只有几句话，永远触发该分支 → 所有人都被当成同一个人。
    因此这里**不使用 FunASR 的窗口内聚类**，而是：
      1. 用 ``sentence_timestamp=True`` 拿到逐句文本与毫秒时间戳；
      2. 按时间戳把该句音频切出来，用 ``spk_model.inference`` 提 192 维声纹；
      3. 交给 :class:`~src.speaker_tracker.SpeakerTracker` 跨窗口匹配，
         得到稳定的说话人标签（命中注册声纹库则用真实姓名）。

注册声纹时同样直接调用 ``spk_model.inference(pcm)`` 取单条向量。
设备统一来自 :class:`~src.device.DeviceInfo`（cuda / mps / cpu）。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from .device import DeviceInfo

log = logging.getLogger("shengchan.asr")


@dataclass
class Segment:
    """一条转写结果（一句话）。

    Attributes:
        track: 音轨，``mic``（本地）或 ``system``（远端）；文件转写时为空。
        speaker: 说话人显示名（注册姓名或 说话人N）。
        text: 识别文本（已加标点）。
        start: 起始时间（秒）。
        end: 结束时间（秒）。
        embedding: 该句提取出的 192 维 CAM++ 声纹向量。
    """

    track: str
    speaker: str
    text: str
    start: float
    end: float
    embedding: Any = None


class ASREngine:
    """把 FunASR 的装配、推理、逐句声纹与说话人追踪封装成统一接口。

    Args:
        device_info: 已解析的设备信息（来自 ``resolve_device``）。
        config: 可选配置字典（``asr`` / ``audio`` / ``speaker`` 三节）。
        voiceprints: 可选 VoiceprintStore，用于匹配注册姓名。
        tracker: 可选 SpeakerTracker；不传则内部按配置新建一个。
    """

    def __init__(self, device_info: DeviceInfo, config: dict[str, Any] | None = None,
                 voiceprints: Any = None, tracker: Any = None):
        self.device_info = device_info
        self.cfg = config or {}
        self.model: Any = None
        self.sample_rate = int(self.cfg.get("audio", {}).get("sample_rate", 16000))
        self.voiceprints = voiceprints
        # 说话人追踪器：跨窗口维护稳定标签（可外部注入以便会话复用）
        self.tracker = tracker

    # ------------------------------------------------------------------ loading
    def load(self, progress: Any = None) -> None:
        """装配并加载 FunASR 模型（严格从随程序发布的本地模型加载，零联网）。

        Args:
            progress: 可选回调 ``fn(str)``，用于把加载阶段反馈到界面日志。

        Raises:
            RuntimeError: 未安装 funasr 时抛出。
            FileNotFoundError: 本地模型缺失时抛出（本版本不会联网下载）。
        """
        from .local_models import enable_offline, resolve_models_config, check_all
        enable_offline()  # 关闭一切联网通道

        try:
            from funasr import AutoModel
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("未安装 funasr，请先 pip install -r requirements.txt") from exc

        if self.tracker is None:
            from .speaker_tracker import SpeakerTracker
            spk_cfg = self.cfg.get("speaker", {})
            self.tracker = SpeakerTracker(
                voiceprints=self.voiceprints,
                threshold=float(spk_cfg.get("threshold", 0.55)),
                auto_register=bool(spk_cfg.get("auto_register", True)),
            )

        # 启动前检查本地模型完整性，缺失时给出明确指引（不静默联网）
        missing = check_all()
        if missing:
            raise FileNotFoundError(
                "本地模型缺失，程序为离线发布版不会自动下载：\n  - " + "\n  - ".join(missing)
            )

        # 把配置里的模型 id 解析为本地快照路径
        kwargs = resolve_models_config(self.cfg)
        kwargs["device"] = self.device_info.device

        if progress:
            progress("从本地加载模型 (device=%s)…" % self.device_info.device)
        try:
            self.model = AutoModel(**kwargs)
        except TypeError:
            # 兼容参数名有差异的 FunASR 版本：去掉 spk_model 重试，
            # 此时说话人标注不可用，但识别本身仍可工作。
            kwargs.pop("spk_model", None)
            if progress:
                progress("AutoModel 参数不兼容，改用无 spk_model 方式加载（说话人标注可能不可用）")
            self.model = AutoModel(**kwargs)

        if progress:
            progress("模型加载完成")
        log.info("FunASR loaded on %s", self.device_info.device)

    # ------------------------------------------------------------- embeddings
    def extract_embedding(self, audio: Any, sr: int = 16000) -> np.ndarray:
        """从语音样本提取一条 L2 归一化的 192 维 CAM++ 声纹向量。

        用于说话人注册：传入 WAV 路径或 float32 PCM 数组，返回可直接交给
        :meth:`VoiceprintStore.register` 的一维向量。

        Args:
            audio: WAV 文件路径，或 16 kHz float32 PCM 数组。
            sr: PCM 的采样率（传文件路径时会被文件实际采样率覆盖）。

        Raises:
            RuntimeError: 声纹模型未加载时抛出。
        """
        if self.model is None or getattr(self.model, "spk_model", None) is None:
            raise RuntimeError("声纹模型(spk_model)未加载，无法注册说话人")
        pcm = audio
        if isinstance(audio, (str, bytes)):
            import soundfile as sf
            pcm, sr = sf.read(audio, dtype="float32")
        pcm = np.asarray(pcm, dtype=np.float32).flatten()
        res, _ = self.model.spk_model.inference(
            [pcm], fs=sr, device=self.device_info.device
        )
        emb = res[0]["spk_embedding"].detach().cpu().numpy().flatten()
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb

    # ---------------------------------------------------------------- inference
    def _generate(self, audio: Any) -> list[Segment]:
        """调用 ASR 推理，返回带逐句时间戳的分段（说话人标签尚未填充）。"""
        res = self.model.generate(input=audio, sentence_timestamp=True)
        return self._parse(res, track="")

    def transcribe_file(self, audio_path: str) -> list[Segment]:
        """离线转写一个完整音频文件（最可靠的调用方式）。"""
        if self.model is None:
            raise RuntimeError("模型尚未加载")
        import soundfile as sf
        pcm, sr = sf.read(audio_path, dtype="float32")
        segs = self._generate(audio_path)
        self._assign_speakers(segs, pcm, sr)
        return segs

    def transcribe_pcm(self, pcm: np.ndarray, track: str = "mic") -> list[Segment]:
        """转写一段 float32 PCM（实时会话走此路径）。"""
        if self.model is None:
            raise RuntimeError("模型尚未加载")
        segs = self._generate(pcm)
        for seg in segs:
            seg.track = track
        self._assign_speakers(segs, np.asarray(pcm, dtype=np.float32), self.sample_rate)
        return segs

    # ---------------------------------------------------------- speaker naming
    def _assign_speakers(self, segs: list[Segment], pcm: np.ndarray, sr: int) -> None:
        """为每句提取声纹并用追踪器分配稳定说话人标签。

        逐句按 ``start/end``（秒）从 ``pcm`` 中切出对应片段。太短的片段
        （< 0.2 秒）无法可靠提声纹，跳过提取，交给追踪器分配兜底标签。
        """
        if getattr(self.model, "spk_model", None) is None or self.tracker is None:
            for seg in segs:
                seg.speaker = "未知"
            return
        min_rel = float(self.cfg.get("speaker", {}).get("min_reliable_seconds", 1.5))
        total = len(pcm)
        for seg in segs:
            s = int(seg.start * sr)
            e = int(seg.end * sr)
            # 留一点边界余量，避免切掉词头词尾
            pad = int(0.05 * sr)
            s = max(0, s - pad)
            e = min(total, e + pad)
            clip = pcm[s:e]
            duration = len(clip) / sr
            reliable = duration >= min_rel
            emb = None
            if duration >= 0.2:
                try:
                    emb = self.extract_embedding(clip, sr=sr)
                except Exception as exc:  # noqa: BLE001
                    log.warning("逐句声纹提取失败: %s", exc)
            seg.embedding = emb
            seg.speaker = self.tracker.assign(emb, reliable=reliable)

    def _parse(self, res: Any, track: str) -> list[Segment]:
        """把 FunASR 多变的结果结构归一化为 :class:`Segment` 列表。

        优先读取 ``sentence_info``（由 ``sentence_timestamp=True`` 产生），
        其中每句是 dict，含 ``text`` / ``start`` / ``end``（毫秒）。
        同时兼容 ``value`` / ``output`` 等其它版本字段。
        """
        if not res:
            return []
        if isinstance(res, dict):
            res = [res]
        if not isinstance(res, (list, tuple)):
            return []
        first = res[0]
        segments: list[Segment] = []
        if not isinstance(first, dict):
            return segments

        info = first.get("sentence_info") or first.get("value") or first.get("output")
        if isinstance(info, list):
            items = info
        elif isinstance(info, dict):
            items = info.get("text") or info.get("segments") or [info]
        else:
            items = [first]

        for item in items:
            if not isinstance(item, dict):
                continue
            text = item.get("text") or item.get("sentence") or item.get("transcript") or ""
            if isinstance(text, list):
                text = "".join(str(t) for t in text)
            text = str(text).strip()
            if not text:
                continue
            # sentence_info 的 start/end 为毫秒，转换为秒
            start = float(item.get("start", 0.0) or 0.0) / 1000.0
            end = float(item.get("end", 0.0) or 0.0) / 1000.0
            segments.append(Segment(track, "", text, start, end))
        return segments
