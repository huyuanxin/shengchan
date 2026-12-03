"""跨平台音频采集：麦克风 + 系统/远程会议回环音。

两路音源分别采集，便于区分「本地说话人」与「远端参会人」：

* 麦克风：用 ``sounddevice``（PortAudio），Windows / macOS / Linux 通用。
* 系统音（远程会议对方的声音）：用 ``soundcard`` 的回环采集。
    - Windows：WASAPI 回环，通常无需额外驱动即可抓到扬声器播放的内容。
    - macOS：需安装 BlackHole / Soundflower 等虚拟声卡，并把会议软件输出
      到该设备。
    - Linux：使用 PulseAudio 的 monitor source。

所有音频统一以 **16 kHz、单声道、float32** 的 numpy 数组、约 200 ms 一块
的粒度，通过 ``sink`` 回调交给上层（Session）。采样率与 FunASR 模型一致，
因此无需重采样。

线程模型：
    - 麦克风用 PortAudio 的回调线程；本类另起一个守护线程仅用于等待停止信号。
      必须持有 ``_mic_stream`` 引用，否则 stream 被 GC 后回调会失效。
    - 系统音用 ``soundcard`` 的 recorder，在独立守护线程里循环读取。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - 未安装时保持可导入，probe() 会如实报告
    sd = None  # type: ignore
try:
    import soundcard as sc
except Exception:  # pragma: no cover - 同上
    sc = None  # type: ignore


# sink 回调签名：(音轨名, float32 PCM) -> None；音轨名为 "mic" 或 "system"
AudioSink = Callable[[str, np.ndarray], None]


@dataclass
class SourceStatus:
    """单个音源的可用性状态。

    Attributes:
        name: 音源标识（``microphone`` / ``system-audio``）。
        ok: 是否可用/已启动。
        detail: 给界面显示的说明（设备名或失败原因）。
    """

    name: str
    ok: bool
    detail: str


@dataclass
class AudioCapture:
    """麦克风与系统音的采集器。

    Attributes:
        sample_rate: 采样率，默认 16000（与 FunASR 一致）。
        channels: 声道数，默认 1（单声道）。
        chunk_ms: 每块时长（毫秒），默认 200。
        separate_tracks: 是否把本地/远端分成两条音轨（预留字段，当前始终分轨）。
        sink: 音频数据回调函数。

    内部字段（``_`` 开头）不对外使用：``_stop`` 停止信号、``_threads`` 采集线程、
    ``_mic_stream`` 麦克风流引用（防止被 GC）。
    """

    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 200
    separate_tracks: bool = True
    sink: AudioSink | None = field(default=None, repr=False)

    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _threads: list[threading.Thread] = field(default_factory=list, repr=False)
    _mic_stream: object | None = field(default=None, repr=False)

    # -------------------------------------------------------------- public API
    def probe(self) -> list[SourceStatus]:
        """探测本机各音源是否可用，返回逐项状态（不启动采集）。

        用于界面上提示用户「麦克风是否插好」「是否需要虚拟声卡」。
        """
        out: list[SourceStatus] = []
        if sd is None:
            out.append(SourceStatus("microphone", False, "sounddevice 未安装"))
        else:
            try:
                devices = sd.query_devices()
                defaults = sd.default.device
                name = "default"
                if isinstance(defaults, (list, tuple)) and defaults[0] is not None:
                    name = devices[int(defaults[0])]["name"]
                out.append(SourceStatus("microphone", True, f"默认输入: {name}"))
            except Exception as exc:  # noqa: BLE001
                out.append(SourceStatus("microphone", False, f"探测失败: {exc}"))

        if sc is None:
            out.append(SourceStatus("system-audio", False, "soundcard 未安装"))
        else:
            try:
                spk = sc.default_speaker()
                mics = sc.all_microphones(include_loopback=True)
                loopbacks = [m for m in mics if getattr(m, "isloopback", False)]
                detail = f"回环设备 {len(loopbacks)} 个，扬声器: {getattr(spk, 'name', '?')}"
                if not loopbacks:
                    detail += "（macOS 需 BlackHole；Linux 需 PulseAudio monitor）"
                out.append(SourceStatus("system-audio", bool(loopbacks), detail))
            except Exception as exc:  # noqa: BLE001
                out.append(SourceStatus("system-audio", False, f"探测失败: {exc}"))
        return out

    def start(self, want_mic: bool = True, want_system: bool = True) -> list[SourceStatus]:
        """按勾选情况启动采集线程，返回各音源的启动结果。"""
        self._stop.clear()
        statuses: list[SourceStatus] = []
        if want_mic:
            statuses.append(self._start_mic())
        if want_system:
            statuses.append(self._start_system())
        return statuses

    def stop(self) -> None:
        """停止所有采集并回收线程：先关麦克风流，再等待各线程退出。"""
        self._stop.set()
        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._mic_stream = None
        for t in list(self._threads):
            try:
                t.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        self._threads.clear()

    # ------------------------------------------------------------- internals
    def _emit(self, track: str, block: np.ndarray) -> None:
        """把一块音频规整为 float32 一维数组后送给 sink。

        多维输入（如立体声）按声道求平均转单声道；空块直接丢弃。
        """
        if block.size == 0:
            return
        pcm = np.asarray(block, dtype=np.float32)
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        if self.sink:
            self.sink(track, pcm)

    def _start_mic(self) -> SourceStatus:
        """打开默认麦克风并建立 PortAudio 输入流。

        音频在 PortAudio 自己的回调线程中推送；这里另起的守护线程只等待
        ``stop()`` 信号，真正的流关闭由 ``stop()`` 完成。
        """
        if sd is None:
            return SourceStatus("microphone", False, "sounddevice 未安装")
        try:
            frames = int(self.sample_rate * self.chunk_ms / 1000)

            def callback(indata, frame_count, time_info, status):  # noqa: ANN001
                # PortAudio 溢出等状态位直接忽略，保持音频流不中断
                self._emit("mic", np.asarray(indata).reshape(-1))

            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=frames,
                callback=callback,
            )
            stream.start()

            def runner():
                while not self._stop.is_set():
                    time.sleep(0.1)
                # stream 由 AudioCapture.stop() 统一关闭

            # 持有引用：stream 被 GC 后回调会失效，PortAudio 需要它存活
            self._mic_stream = stream
            t = threading.Thread(target=runner, name="mic-capture", daemon=True)
            t.start()
            self._threads.append(t)
            return SourceStatus("microphone", True, "麦克风采集已启动")
        except Exception as exc:  # noqa: BLE001
            return SourceStatus("microphone", False, f"启动失败: {exc}")

    def _start_system(self) -> SourceStatus:
        """打开系统回环设备采集远端音频。

        取第一个可用的回环设备。若没有任何程序在播放声音，recorder 可能抛错，
        此时线程静默退出；用户可重新点击开始或检查虚拟声卡设置。
        """
        if sc is None:
            return SourceStatus("system-audio", False, "soundcard 未安装")
        try:
            spk = sc.default_speaker()
            loopbacks = [m for m in sc.all_microphones(include_loopback=True)
                         if getattr(m, "isloopback", False)]
            if not loopbacks:
                return SourceStatus(
                    "system-audio", False,
                    "未发现回环设备（Windows 通常自带；macOS 装 BlackHole；Linux 用 PulseAudio monitor）",
                )
            loopback = loopbacks[0]
            frames = int(self.sample_rate * self.chunk_ms / 1000)

            def runner():
                try:
                    with loopback.recorder(samplerate=self.sample_rate, channels=1) as rec:
                        while not self._stop.is_set():
                            data = rec.record(numframes=frames)
                            self._emit("system", np.asarray(data).reshape(-1))
                except Exception:  # noqa: BLE001
                    # 无人播放音频时回环可能失败；下次 probe() 会如实反映状态
                    pass

            t = threading.Thread(target=runner, name="system-capture", daemon=True)
            t.start()
            self._threads.append(t)
            return SourceStatus("system-audio", True, f"系统回环已启动: {getattr(loopback, 'name', '?')}")
        except Exception as exc:  # noqa: BLE001
            return SourceStatus("system-audio", False, f"启动失败: {exc}")
