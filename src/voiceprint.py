"""持久化声纹库：说话人注册、命名、匹配与误识别纠正。

为每个注册人保存 L2 归一化的 192 维 CAM++ 声纹。质心由保存的样本向量
(``embeddings``) 计算得出，因此**移除误并入的样本后可重算质心**——这是
误识别纠正的基础。

两种记录来源：
    - 手动：用户在界面填姓名 + 样本注册（auto=False）。
    - 自动：会议识别到新说话人自动入库，暂用「说话人N」占位名（auto=True），可改名。

误识别纠正（重要）：
    - ``frozen``：冻结某人，后续匹配到他时不再并入新样本，防止错误声纹被污染。
    - ``remove_sample`` / ``reassign_sample``：把误并入的某条样本移除或转给他人，
      并立即重算双方质心。

数据存于 JSON（默认 ``voiceprints.json``），结构（version 3）::

    {"version": 3, "threshold": 0.5,
     "speakers": [{"name": "张三", "embedding": [...], "embeddings": [[...], ...],
                   "samples": 2, "auto": false, "frozen": false,
                   "created_at": "2026-..."}]}

兼容旧版（version 1/2，只有 embedding 和 samples）的记录。
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_THRESHOLD = 0.5


@dataclass
class Voiceprint:
    """一条注册记录。

    Attributes:
        name: 姓名（唯一键；自动入库存的是「说话人N」占位名）。
        embedding: 192 维归一化质心（便于 JSON 与旧版兼容；由 embeddings 重算）。
        embeddings: 该人的所有样本向量（列表的列表），用于移除/转移样本后重算质心。
        samples: 样本数量。
        auto: True=自动入库占位名；False=手动注册或用户已确认。
        frozen: True=冻结，匹配到该人时不再并入新样本（防污染）。
        created_at: 首次注册时间。
    """

    name: str
    embedding: list[float]
    embeddings: list[list[float]] = field(default_factory=list)
    samples: int = 1
    auto: bool = False
    frozen: bool = False
    created_at: str = ""

    def __post_init__(self):
        # 旧记录没有 embeddings：用质心作为唯一样本
        if not self.embeddings and self.embedding:
            self.embeddings = [list(self.embedding)]
        if self.samples < 1:
            self.samples = max(1, len(self.embeddings))


class VoiceprintStore:
    """线程安全、JSON 持久化的声纹库（支持误识别纠正）。

    Args:
        path: 库文件路径。
        threshold: 匹配阈值（余弦相似度）。
    """

    def __init__(self, path: str | Path = "voiceprints.json",
                 threshold: float = DEFAULT_THRESHOLD,
                 model_id: str = ""):
        self.path = Path(path)
        self.threshold = threshold
        self.model_id = model_id  # 生成此库向量的声纹模型 id
        self.model_mismatch = False  # 载入的库与当前模型是否不匹配
        self._lock = threading.RLock()
        self._items: list[Voiceprint] = []
        self._load()

    # ------------------------------------------------------------------ io
    def _load(self) -> None:
        """从 JSON 载入；兼容旧版字段；检测声纹模型是否匹配。"""
        with self._lock:
            if not self.path.exists():
                return
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                stored_model = data.get("model_id", "")
                # 旧库没有 model_id：视为旧模型（cam++），与新模型不匹配
                if self.model_id and stored_model and stored_model != self.model_id:
                    self.model_mismatch = True
                elif self.model_id and not stored_model and self._items_need_model_check(data):
                    self.model_mismatch = True
                self._items = []
                for d in data.get("speakers", []):
                    d.setdefault("auto", False)
                    d.setdefault("frozen", False)
                    self._items.append(Voiceprint(**d))
            except Exception:  # noqa: BLE001
                self._items = []

    @staticmethod
    def _items_need_model_check(data: dict) -> bool:
        """旧库（version<=3 且无 model_id）含有向量时需要模型检查。"""
        return bool(data.get("speakers"))

    def _save(self) -> None:
        """原子写入：先写临时文件再替换。"""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {"version": 4, "model_id": self.model_id,
                    "threshold": self.threshold,
                    "speakers": [asdict(v) for v in self._items]}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            self.model_mismatch = False

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64).flatten()
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    @staticmethod
    def _centroid(embeddings: list[list[float]]) -> list[float]:
        """把一组样本向量平均并归一化，得到质心。"""
        if not embeddings:
            return []
        avg = np.mean([np.asarray(e, dtype=np.float64) for e in embeddings], axis=0)
        return VoiceprintStore._normalize(avg).tolist()

    def _find(self, name: str) -> Voiceprint | None:
        return next((v for v in self._items if v.name == name), None)

    # -------------------------------------------------------------- CRUD
    def register(self, name: str, embedding: np.ndarray, auto: bool = False) -> bool:
        """注册或更新一个人；新样本加入 embeddings 并重算质心。

        Args:
            name: 姓名。
            embedding: 192 维声纹向量。
            auto: True=自动入库占位名。

        Returns:
            True=新增，False=更新已有记录或姓名为空。
        """
        name = name.strip()
        if not name:
            return False
        emb = self._normalize(embedding).tolist()
        with self._lock:
            vp = self._find(name)
            if vp:
                if vp.frozen:
                    return False  # 冻结者不接受新样本，防止污染
                vp.embeddings.append(emb)
                vp.samples = len(vp.embeddings)
                vp.embedding = self._centroid(vp.embeddings)
                if not auto:
                    vp.auto = False
                self._save()
                return False
            self._items.append(Voiceprint(
                name=name, embedding=emb, embeddings=[emb], samples=1, auto=auto,
                created_at=datetime.now().isoformat(timespec="seconds"),
            ))
            self._save()
            return True

    def next_auto_name(self) -> str:
        """分配未占用的自动说话人名（说话人1/2…）。"""
        with self._lock:
            used = {v.name for v in self._items}
            i = 1
            while f"说话人{i}" in used:
                i += 1
            return f"说话人{i}"

    def delete(self, name: str) -> bool:
        """删除一条记录。"""
        with self._lock:
            before = len(self._items)
            self._items = [v for v in self._items if v.name != name]
            if len(self._items) != before:
                self._save()
                return True
            return False

    def rename(self, old: str, new: str) -> bool:
        """重命名并清除 auto 标记（视为用户确认）；目标名冲突则拒绝。"""
        new = new.strip()
        if not new:
            return False
        with self._lock:
            if any(v.name == new for v in self._items if v.name != old):
                return False
            vp = self._find(old)
            if vp is None:
                return False
            vp.name = new
            vp.auto = False
            self._save()
            return True

    def list(self) -> list[dict[str, Any]]:
        """返回记录摘要（含 frozen/auto），供界面列表展示。"""
        with self._lock:
            return [{"name": v.name, "samples": len(v.embeddings), "auto": v.auto,
                     "frozen": v.frozen, "created_at": v.created_at} for v in self._items]

    def get(self, name: str) -> np.ndarray | None:
        """取归一化质心向量。"""
        with self._lock:
            vp = self._find(name)
            return self._normalize(np.asarray(vp.embedding)) if vp and vp.embedding else None

    def set_frozen(self, name: str, frozen: bool) -> bool:
        """冻结/解冻某人：冻结后不再并入新样本，防止误匹配污染声纹。"""
        with self._lock:
            vp = self._find(name)
            if vp is None:
                return False
            vp.frozen = frozen
            self._save()
            return True

    def is_frozen(self, name: str) -> bool:
        with self._lock:
            vp = self._find(name)
            return bool(vp and vp.frozen)

    # -------------------------------------------------------------- match
    def match_with_score(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """返回最相似姓名与余弦分数（低于阈值返回 None）。

        若声纹库由另一个模型生成（向量空间不同），拒绝匹配，避免误认。
        """
        if not self._items or self.model_mismatch:
            return None, 0.0
        emb = self._normalize(embedding)
        best_name, best_score = None, -1.0
        with self._lock:
            for vp in self._items:
                if not vp.embedding:
                    continue
                score = float(emb @ self._normalize(np.asarray(vp.embedding)))
                if score > best_score:
                    best_name, best_score = vp.name, score
        return (best_name if best_score >= self.threshold else None), best_score

    def match(self, embedding: np.ndarray, threshold: float | None = None) -> str | None:
        """返回最相似的注册姓名，低于阈值返回 None。"""
        name, score = self.match_with_score(embedding)
        thr = self.threshold if threshold is None else threshold
        return name if name and score >= thr else None

    # --------------------------------------------------- 误识别纠正
    def get_samples(self, name: str) -> list[np.ndarray]:
        """取某人所有样本向量（供纠正界面展示/选择）。"""
        with self._lock:
            vp = self._find(name)
            return [self._normalize(np.asarray(e)) for e in vp.embeddings] if vp else []

    def find_sample(self, name: str, embedding: np.ndarray) -> int | None:
        """在 name 的样本中找与 embedding 最相似的样本索引。

        用于「实时转写里修正」：该句的声纹当时被并入了 name，据此定位并移走。
        """
        with self._lock:
            vp = self._find(name)
            if vp is None or not vp.embeddings:
                return None
            emb = self._normalize(embedding)
            best, best_score = None, -1.0
            for i, e in enumerate(vp.embeddings):
                score = float(emb @ self._normalize(np.asarray(e)))
                if score > best_score:
                    best, best_score = i, score
            return best

    def remove_sample(self, name: str, index: int) -> bool:
        """移除某人的第 index 条样本并重算质心（用于剔除误并入的样本）。"""
        with self._lock:
            vp = self._find(name)
            if vp is None or index < 0 or index >= len(vp.embeddings):
                return False
            vp.embeddings.pop(index)
            if vp.embeddings:
                vp.embedding = self._centroid(vp.embeddings)
                vp.samples = len(vp.embeddings)
            else:
                # 没样本了就删除该人
                self._items.remove(vp)
            self._save()
            return True

    def reassign_sample(self, src: str, index: int, dst: str) -> bool:
        """把 src 的第 index 条样本转移给 dst（dst 不存在则新建），双方重算质心。

        用于纠正「A 的声音误匹配成 B」：把误并入 B 的那条样本移回 A。
        """
        with self._lock:
            s = self._find(src)
            if s is None or index < 0 or index >= len(s.embeddings):
                return False
            vec = s.embeddings.pop(index)
            s.embedding = self._centroid(s.embeddings) if s.embeddings else []
            s.samples = len(s.embeddings)
            if not s.embeddings:
                self._items.remove(s)
            d = self._find(dst)
            if d:
                d.embeddings.append(vec)
                d.embedding = self._centroid(d.embeddings)
                d.samples = len(d.embeddings)
            else:
                self._items.append(Voiceprint(
                    name=dst, embedding=vec, embeddings=[vec], samples=1, auto=False,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                ))
            self._save()
            return True
