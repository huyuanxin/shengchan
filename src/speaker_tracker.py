"""跨窗口说话人追踪器。

背景：FunASR 的 CAM++ 聚类后端在「片段数 < 20」时硬编码把所有片段标为
说话人 0（见 funasr/models/campplus/cluster_backend.py）。我们每个识别窗口
只有几句话，永远触发该分支，导致**所有发言都被当成同一个人**。

解决办法：绕开 FunASR 的窗口内聚类，自己对每一句提取 CAM++ 声纹，然后：
    1. **优先匹配持久声纹库**（voiceprints.json）——无论手动注册还是自动入库，
       库是姓名的唯一事实来源，跨会话稳定；
    2. 命中则复用库中姓名，并持续把新样本并入库中质心（越听越准）；
    3. 库里没有的新说话人：可靠样本**自动入库**，暂用「说话人N」占位名，
       用户可在声纹库对话框里改成真实姓名；
    4. 不可靠短句（如"嗯"）只做弱匹配，不新建、不污染质心。
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger("shengchan.tracker")


@dataclass
class TrackedSpeaker:
    """一个在本次会议中持续追踪的说话人。"""

    label: str                          # 显示名（库内姓名）
    centroid: np.ndarray                # 归一化 192 维质心
    hits: int = 1                       # 被匹配到的次数
    in_library: bool = False            # 是否已入声纹库


class SpeakerTracker:
    """跨窗口的稳定说话人追踪（线程安全）。

    Args:
        voiceprints: VoiceprintStore。提供时启用「入库 + 优先匹配」；
            为 None 时退化为仅本次会话内的临时标签。
        threshold: 判定两句属于同一人的余弦阈值（默认 0.55）。
        min_reliable_seconds: 短于此长度的音频声纹不可靠，不用于新建/更新。
        auto_register: 是否把识别到的新说话人自动写入声纹库（默认 True）。
    """

    def __init__(self, voiceprints: Any = None, threshold: float = 0.55,
                 min_reliable_seconds: float = 1.5, auto_register: bool = True):
        self.voiceprints = voiceprints
        self.threshold = threshold
        self.min_reliable_seconds = min_reliable_seconds
        self.auto_register = auto_register
        self._speakers: list[TrackedSpeaker] = []
        self._lock = threading.RLock()

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64).flatten()
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def reset(self) -> None:
        """开始新会议时清空会话内追踪状态（声纹库本身保留）。"""
        with self._lock:
            self._speakers.clear()

    def assign(self, embedding: np.ndarray, reliable: bool = True) -> str:
        """为一句声纹分配稳定显示名。

        流程：
            1. 可靠样本先匹配声纹库；命中 → 用库中姓名，并把该样本并入库中质心；
            2. 匹配本次会话已追踪者（兜底，库被禁用时用）；
            3. 可靠且开启自动入库 → 以「说话人N」占位名写入库，返回该名；
            4. 不可靠短句 → 放宽门槛做弱匹配，不匹配则归到最接近者或"未知"。

        Args:
            embedding: 单句的 192 维 CAM++ 声纹向量。
            reliable: 音频长度是否足够（短句声纹不稳，不新建/不更新）。

        Returns:
            稳定的显示名。
        """
        if embedding is None:
            return "未知" if not reliable else self._fallback_label()
        emb = self._normalize(embedding)
        with self._lock:
            # 1) 声纹库优先（唯一事实来源）
            if self.voiceprints is not None:
                name, score = self.voiceprints.match_with_score(emb)
                if name:
                    self._remember(name, emb, in_library=True)
                    return name

            # 2) 匹配本会话已追踪者
            eff_thr = self.threshold * 0.7 if not reliable else self.threshold
            best, best_score = None, -1.0
            for spk in self._speakers:
                score = float(emb @ spk.centroid)
                if score > best_score:
                    best, best_score = spk, score
            if best is not None and best_score >= eff_thr:
                if reliable:
                    self._remember(best.label, emb, in_library=best.in_library)
                return best.label

            # 3) 不可靠短句：不新建，归到最接近者
            if not reliable:
                return best.label if best is not None else "未知"

            # 4) 可靠新说话人：入库（占位名）或仅会话内临时标签
            if self.voiceprints is not None and self.auto_register:
                name = self.voiceprints.next_auto_name()
                self.voiceprints.register(name, emb, auto=True)
                log.info("新说话人自动入库: %s", name)
            else:
                name = self._fallback_label()
            self._speakers.append(TrackedSpeaker(
                label=name, centroid=emb.copy(), in_library=self.voiceprints is not None
            ))
            return name

    def _remember(self, label: str, emb: np.ndarray, in_library: bool) -> None:
        """把一次命中并入说话人质心；来自库的同时并入库（多样本更准）。"""
        found = next((s for s in self._speakers if s.label == label), None)
        if found:
            merged = (found.centroid * found.hits + emb) / (found.hits + 1)
            found.centroid = self._normalize(merged)
            found.hits += 1
        else:
            self._speakers.append(TrackedSpeaker(
                label=label, centroid=emb.copy(), in_library=in_library
            ))
        # 声纹库质心也随会话推进更新（register 会重算质心）。
        # 冻结者不接受新样本，防止误匹配污染；auto 标记保留到用户改名时清除。
        if in_library and self.voiceprints is not None:
            rec = next((v for v in self.voiceprints.list() if v["name"] == label), None)
            if rec and not rec.get("frozen"):
                self.voiceprints.register(label, emb, auto=rec.get("auto", False))

    def _fallback_label(self) -> str:
        """无声纹库时的会话内临时标签（说话人1/2…）。"""
        used = {s.label for s in self._speakers}
        i = 1
        while f"说话人{i}" in used:
            i += 1
        return f"说话人{i}"

    @property
    def speaker_count(self) -> int:
        """本场会议已追踪到的说话人数量。"""
        with self._lock:
            return len(self._speakers)
