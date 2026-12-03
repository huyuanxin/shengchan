"""会话编排：缓冲音频、调用 ASR 引擎、输出转写与录音文件。

MVP 的设计取舍：采用「滚动缓冲 + 每隔几秒做一次离线识别」而非逐字流式。
原因：
    1. 比手写 FunASR 流式状态更稳定；
    2. 较长的时间窗让说话人分离更准确；
    3. 相邻窗口保留 ``overlap_seconds`` 秒重叠，避免把词切断。

两路音轨（mic / system）分别缓冲、分别识别、分别录音，最终在界面上以
「本地 / 远端」区分显示。

线程模型：
    - 音频采集线程（见 AudioCapture）把 PCM 推进 ``_buffers``；
    - ``_loop`` 工作线程定期检查缓冲并触发推理；
    - 所有对 ``_buffers`` 的访问都受 ``_lock`` 保护。

停止的线程安全（重要）：
    模型加载可能需要几秒，期间用户就可能点「停止」。为此把停止拆成两步：
    ``request_stop()`` 只置事件标志（非阻塞、任意时刻可调用），真正的清理
    在 ``stop()`` 中完成（幂等）。这样既不会 stop/start 竞态，也不会卡 GUI。
"""
from __future__ import annotations

import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .asr_engine import ASREngine, Segment
from .audio import AudioCapture, SourceStatus
from .voiceprint import VoiceprintStore

# 回调类型：收到一段格式化后的转写文本 / 状态文本
TranscriptCb = Callable[[str], None]
StatusCb = Callable[[str], None]


@dataclass
class SessionOptions:
    """一次会议会话的配置。

    Attributes:
        device: 设备请求值，传给 ``resolve_device``。
        want_mic / want_system: 是否采集麦克风 / 系统音。
        model / spk_model: 模型覆盖值（当前主要由引擎默认值决定）。
        chunk_seconds: 每次识别的音频窗口长度（秒）。
        overlap_seconds: 相邻窗口的重叠长度（秒），防止切断词语。
        output_dir: 录音 WAV 的输出目录。
        voiceprints: 可选声纹库，用于把说话人映射为注册姓名。
    """

    device: str = "auto"
    want_mic: bool = True
    want_system: bool = True
    model: str = "auto"
    spk_model: str = "auto"
    chunk_seconds: float = 6.0
    overlap_seconds: float = 1.0
    output_dir: str = "recordings"
    voiceprints: VoiceprintStore | None = None


class Session:
    """管理一次会议的完整生命周期：加载模型 → 采集 → 识别 → 落盘。"""

    def __init__(
        self,
        options: SessionOptions,
        engine: ASREngine,
        on_transcript: TranscriptCb,
        on_status: StatusCb,
        config: dict[str, Any] | None = None,
        on_segments: Callable[[list[Segment]], None] | None = None,
    ):
        self.opts = options
        self.engine = engine
        self.on_transcript = on_transcript
        self.on_status = on_status
        # 可选：把带声纹向量的原始 Segment 送给界面，用于「转写里修正说话人」
        self.on_segments = on_segments
        self.config = config or {}

        # 采样率/块大小来自配置（AudioCapture 默认 16000/200ms）
        acfg = self.config.get("audio", {})
        self.capture = AudioCapture(
            sink=self._on_audio,
            sample_rate=int(acfg.get("sample_rate", 16000)),
            channels=int(acfg.get("channels", 1)),
            chunk_ms=int(acfg.get("chunk_ms", 200)),
        )
        self._buffers: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()            # 推理循环停止信号
        self._stop_requested = threading.Event()  # 用户请求停止（加载阶段也可置位）
        self._stopped = threading.Event()         # stop() 是否已执行完（保证幂等）
        self._worker: threading.Thread | None = None
        # track -> (wave 写入器, 文件路径)
        self._wav_files: dict[str, Any] = {}

    # ------------------------------------------------------------------ control
    def request_stop(self) -> None:
        """线程安全地请求停止：只置标志、不阻塞，可在任意阶段调用。

        真正的清理由 :meth:`stop` 在后台线程中完成。
        """
        self._stop_requested.set()

    def wait_for_stop(self) -> None:
        """阻塞等待用户发出停止请求（由后台 worker 线程调用）。

        ``start()`` 启动采集后会立即返回，worker 必须在这里等待，
        否则会误以为会话结束而立刻清理。用户点「停止」时
        :meth:`request_stop` 置位，本方法返回，再由 worker 调 ``stop()``。
        """
        self._stop_requested.wait()

    def start(self) -> list[SourceStatus]:
        """加载模型、打开录音文件、启动采集与推理线程。

        模型加载完成后会检查 :meth:`request_stop` 是否已置位：若加载期间用户
        点了停止，则跳过采集直接返回，避免 stop/start 竞态；清理交给 stop()。

        Returns:
            各音源的启动状态，供界面提示。
        """
        self.on_status("加载模型（可能需几秒）…")
        self.engine.load(progress=self.on_status)

        # 加载阶段用户可能已请求停止：不再启动采集
        if self._stop_requested.is_set():
            self.on_status("已请求停止，跳过采集")
            return []

        self.on_status("模型就绪，启动音频采集…")
        self._stop.clear()

        # 每条音轨各写一个 16-bit PCM WAV 文件
        out = Path(self.opts.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time())
        for track in ("mic", "system"):
            path = out / f"{track}_{stamp}.wav"
            wf = wave.open(str(path), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.capture.sample_rate)
            self._wav_files[track] = (wf, path)

        statuses = self.capture.start(self.opts.want_mic, self.opts.want_system)
        self._worker = threading.Thread(target=self._loop, name="asr-worker", daemon=True)
        self._worker.start()
        return statuses

    def stop(self) -> None:
        """停止采集、冲刷剩余音频、关闭 WAV 文件（幂等，可安全多次调用）。"""
        if self._stopped.is_set():
            return
        self._stopped.set()
        self._stop.set()
        self.capture.stop()
        if self._worker:
            self._worker.join(timeout=5)
        # 只有真正启动过采集才有尾部音频需要冲刷；加载阶段就停止则跳过
        if self._worker is not None:
            self._flush_all(final=True)
        for wf, path in self._wav_files.values():
            try:
                wf.close()
                self.on_status(f"录音已保存: {path}")
            except Exception:  # noqa: BLE001
                pass
        self._wav_files.clear()
        self.on_status("会话已停止")

    # ------------------------------------------------------------------- audio
    def _on_audio(self, track: str, pcm: np.ndarray) -> None:
        """采集回调：把 PCM 追加到对应音轨的缓冲，并同步写入 WAV。"""
        with self._lock:
            buf = self._buffers.setdefault(track, np.empty(0, dtype=np.float32))
            self._buffers[track] = np.concatenate([buf, pcm])
            wf = self._wav_files.get(track)
            if wf:
                # float32 [-1,1] -> 16-bit PCM
                pcm16 = (np.clip(pcm, -1, 1) * 32767).astype("<i2")
                wf[0].writeframes(pcm16.tobytes())

    # -------------------------------------------------------------- inference
    def _loop(self) -> None:
        """推理工作线程：缓冲够一个窗口就取出来识别，保留尾部重叠。"""
        sr = self.capture.sample_rate
        need = int(self.opts.chunk_seconds * sr)
        overlap = int(self.opts.overlap_seconds * sr)
        while not self._stop.is_set():
            self._stop.wait(1.0)
            for track in ("mic", "system"):
                with self._lock:
                    buf = self._buffers.get(track, np.empty(0, dtype=np.float32))
                if buf.size < need:
                    continue
                window = buf[:need]
                with self._lock:
                    # 去掉已识别部分，但保留 overlap 秒防止切断词语
                    self._buffers[track] = buf[need - overlap:]
                self._infer(track, window)
        # 线程退出前冲刷一次（stop() 里还会再冲刷尾部）
        self._flush_all(final=False)

    def _flush_all(self, final: bool) -> None:
        """把所有音轨缓冲中的剩余音频送去重识别并清空缓冲。

        ``final`` 参数目前仅作语义标记（区分停止时冲刷与退出时冲刷）。
        """
        for track in ("mic", "system"):
            with self._lock:
                buf = self._buffers.get(track, np.empty(0, dtype=np.float32))
                self._buffers[track] = np.empty(0, dtype=np.float32)
            if buf.size > 0:
                self._infer(track, buf)

    def _infer(self, track: str, pcm: np.ndarray) -> None:
        """对一段 PCM 做识别，并把每条结果以可读格式回调给界面。"""
        try:
            segs: list[Segment] = self.engine.transcribe_pcm(pcm, track=track)
        except Exception as exc:  # noqa: BLE001
            self.on_status(f"[{track}] 识别失败: {exc}")
            return
        # 先送结构化分段（含声纹向量），界面据此建立可修正的转写记录
        if self.on_segments:
            try:
                self.on_segments(segs)
            except Exception as exc:  # noqa: BLE001
                self.on_status(f"分段回调失败: {exc}")
        for seg in segs:
            label = "本地" if track == "mic" else "远端"
            self.on_transcript(f"[{label}·{seg.speaker}] {seg.text}")

    @property
    def sample_rate(self) -> int:
        """当前采集采样率（通常 16000）。"""
        return self.capture.sample_rate
