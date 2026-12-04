"""PySide6 桌面界面。

包含三个部分：
    - ``_SessionWorker``：在后台线程跑会议会话，通过信号把转写/状态送回界面；
    - ``_RegisterWorker``：在后台线程加载模型并从 WAV / 麦克风提取声纹；
    - ``_VoiceprintDialog`` / ``MainWindow``：声纹库管理与主窗口。

所有耗时操作（模型加载、音频采集、推理、录音）都不在主线程执行，
避免界面卡死；线程间只通过 Qt 信号传递字符串/数组，不直接操作控件。
"""
from __future__ import annotations

import sys
import tempfile
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QThread, Slot
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QComboBox, QCheckBox, QPushButton, QLabel, QGroupBox,
    QMessageBox, QSplitter, QPlainTextEdit, QDialog, QLineEdit,
    QListWidget, QListWidgetItem, QFileDialog, QDialogButtonBox, QProgressBar,
)

from .config import load_config, resolve_path
from .local_models import check_all, download_all, disable_offline, enable_offline, REQUIRED_MODELS
from .device import describe, resolve_device, available_devices
from .session import Session, SessionOptions
from .asr_engine import ASREngine
from .voiceprint import VoiceprintStore
from .style import (
    apply_theme, title_label, section_label, hint_label, badge_label,
    PRIMARY, SUCCESS, DANGER, TEXT_DIM, TEXT, ACCENT,
)


class _DownloadWorker(QThread):
    """后台下载缺失的模型（仅首次；之后永久离线使用）。

    Signals:
        progress: ``(当前, 总数, 模型id, 状态文本)``。
        done: ``(成功与否, 信息文本)``。
    """

    progress = Signal(int, int, str, str)
    done = Signal(bool, str)

    def run(self):
        try:
            disable_offline()  # 下载阶段必须联网
            paths = download_all(
                progress=lambda i, n, mid, s: self.progress.emit(i, n, mid, s)
            )
            missing = check_all()
            if missing:
                self.done.emit(False, f"下载后仍有缺失: {', '.join(missing)}")
            else:
                enable_offline()  # 下载完成，恢复离线模式
                self.done.emit(True, f"模型就绪（{len(paths)} 个），之后无需联网。")
        except Exception as exc:  # noqa: BLE001
            self.done.emit(False, str(exc))


class _DownloadDialog(QDialog):
    """首次运行的模型下载对话框，展示 4 个模型的下载进度。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("首次运行 · 下载模型")
        self.resize(560, 360)
        self.setModal(True)
        self._worker: _DownloadWorker | None = None
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        layout.addWidget(section_label("声阐需要下载 4 个语音模型（约 1.16 GB）"))
        layout.addWidget(hint_label(
            "只需下载一次，之后全程离线使用，不再检查更新或联网。"
            "下载速度取决于网络，请耐心等待。"
        ))
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, len(REQUIRED_MODELS))
        layout.addWidget(self.progress_bar)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        layout.addWidget(self.detail)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("开始下载")
        self.start_btn.setObjectName("primary")
        self.close_btn = QPushButton("稍后")
        self.close_btn.setObjectName("secondary")
        btn_row.addStretch(1)
        btn_row.addWidget(self.close_btn)
        btn_row.addWidget(self.start_btn)
        layout.addLayout(btn_row)

        self.start_btn.clicked.connect(self.on_start)
        self.close_btn.clicked.connect(self.reject)

    def on_start(self):
        self.start_btn.setEnabled(False)
        self.close_btn.setEnabled(False)
        self._worker = _DownloadWorker()
        self._worker.progress.connect(self.on_progress)
        self._worker.done.connect(self.on_done)
        self._worker.start()

    @Slot(int, int, str, str)
    def on_progress(self, i: int, n: int, model_id: str, status: str):
        self.progress_bar.setValue(i)
        self.detail.appendPlainText(f"[{i}/{n}] {model_id.split('/')[-1]}: {status}")

    @Slot(bool, str)
    def on_done(self, ok: bool, msg: str):
        self.detail.appendPlainText(msg)
        if ok:
            QMessageBox.information(self, "完成", msg)
            self.accept()
        else:
            QMessageBox.warning(self, "下载失败", msg)
            self.start_btn.setEnabled(True)
            self.close_btn.setEnabled(True)


class _RegisterWorker(QThread):
    """后台加载模型并从 WAV 文件或麦克风提取说话人声纹。

    Signals:
        status: 进度提示文本。
        done: ``(姓名, 声纹向量)``；失败时向量为 None。
    """

    status = Signal(str)
    done = Signal(str, object)

    def __init__(self, name: str, source: str, wav_path: str = "",
                 device: str = "auto", record_seconds: float = 6.0,
                 config: dict | None = None):
        super().__init__()
        self.name = name
        self.source = source  # "file" 或 "mic"
        self.wav_path = wav_path
        self.device = device
        self.record_seconds = record_seconds
        self.config = config or {}

    def run(self):
        """录制/读取样本 → 加载模型 → 提取声纹 → 通过 done 信号回传。"""
        temp_wav = None
        try:
            if self.source == "mic":
                self.status.emit("录音中，请说话…")
                temp_wav = self._record_mic()
                if not temp_wav:
                    self.status.emit("录音失败或没有音频输入")
                    self.done.emit(self.name, None)
                    return
                audio = temp_wav
            else:
                audio = self.wav_path

            self.status.emit("加载声纹模型…")
            engine = ASREngine(resolve_device(self.device), config=self.config)
            engine.load(progress=lambda m: self.status.emit(m))
            self.status.emit("提取声纹特征…")
            emb = engine.extract_embedding(audio)
            self.done.emit(self.name, emb)
        except Exception as exc:  # noqa: BLE001
            self.status.emit(f"注册失败: {exc}")
            self.done.emit(self.name, None)
        finally:
            if temp_wav:
                try:
                    Path(temp_wav).unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    pass

    def _record_mic(self) -> str | None:
        """用 sounddevice 录一段麦克风音频到临时 WAV，失败返回 None。"""
        import numpy as np
        import sounddevice as sd
        import soundfile as sf
        # 采样率跟随配置（需与声纹模型一致，默认 16000）
        sr = int(self.config.get("audio", {}).get("sample_rate", 16000))
        frames: list[np.ndarray] = []

        def cb(indata, frame_count, time_info, status):  # noqa: ANN001
            frames.append(np.array(indata, dtype=np.float32).reshape(-1))

        try:
            stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                                    blocksize=int(sr * 0.2), callback=cb)
            with stream:
                sd.sleep(int(self.record_seconds * 1000))
        except Exception as exc:  # noqa: BLE001
            self.status.emit(f"麦克风打开失败: {exc}")
            return None
        if not frames:
            return None
        pcm = np.concatenate(frames)
        out = str(Path(tempfile.gettempdir()) / f"mh_enroll_{datetime.now():%Y%m%d%H%M%S}.wav")
        sf.write(out, pcm, sr)
        return out


class _SessionWorker(QThread):
    """在 GUI 线程之外运行一场会议会话。

    Signals:
        transcript: 格式化后的转写文本（含时间戳、音轨、说话人）。
        status: 模型加载 / 采集 / 错误等状态文本。
        finished: 线程结束（用于恢复按钮状态）。
    """

    transcript = Signal(str)
    status = Signal(str)
    segments = Signal(object)  # list[(name, embedding_ndarray)]，用于转写内修正
    finished = Signal()

    def __init__(self, opts: SessionOptions, config: dict):
        super().__init__()
        self.opts = opts
        self.config = config
        self.session: Session | None = None
        self._early_stop = False  # session 创建前收到的停止请求

    def run(self):
        try:
            dev = resolve_device(self.opts.device)
            # 设备来自 UI（已覆盖配置文件），但 --device 不在 UI 中；这里统一
            # 把 UI 选择写回 config，保证引擎与会话读到同一份配置。
            run_cfg = dict(self.config)
            run_cfg.setdefault("asr", {})
            run_cfg["asr"] = dict(run_cfg["asr"], device=self.opts.device)
            # 每场会议新建一个说话人追踪器：新说话人自动入库，优先匹配声纹库
            from .speaker_tracker import SpeakerTracker
            spk_cfg = run_cfg.get("speaker", {})
            tracker = SpeakerTracker(
                voiceprints=self.opts.voiceprints,
                threshold=float(spk_cfg.get("threshold", 0.55)),
                auto_register=bool(spk_cfg.get("auto_register", True)),
            )
            engine = ASREngine(
                dev, config=run_cfg, voiceprints=self.opts.voiceprints, tracker=tracker
            )
            def _on_segments(segs):
                # 把带声纹的分段转成轻量结构送回界面（numpy 向量随 object 传递）
                self.segments.emit([
                    (s.speaker, s.embedding) for s in segs if s.embedding is not None
                ])

            self.session = Session(
                self.opts, engine,
                on_transcript=lambda t: self.transcript.emit(t),
                on_status=lambda s: self.status.emit(s),
                config=run_cfg,
                on_segments=_on_segments,
            )
            # 若 session 创建前就已收到停止请求，补置标志
            if self._early_stop:
                self.session.request_stop()
            # start() 内部加载模型并启动采集；期间用户可能已请求停止，
            # start() 会检测到标志并跳过采集，随后由下面的 finally 清理。
            self.session.start()
            # 采集已启动：阻塞等待用户的停止请求（在后台线程，不卡 GUI）。
            # 若加载阶段已请求停止，wait_for_stop 立即返回。
            self.session.wait_for_stop()
        except Exception as exc:  # noqa: BLE001
            self.status.emit(f"启动失败: {exc}")
        finally:
            # 真正的停止清理由本后台线程完成（幂等），不阻塞 GUI 线程
            if self.session:
                self.session.stop()
            self.finished.emit()

    def request_stop(self):
        """由界面调用：只置停止标志，非阻塞，可在模型加载阶段调用。"""
        if self.session:
            self.session.request_stop()
        else:
            # session 尚未创建（线程刚启动）：在 run() 创建后立即检查该标志
            self._early_stop = True


class _TranscriptItemWidget(QWidget):
    """转写区一行：时间 + 说话人 + 正文 + 操作按钮，全部垂直居中对齐。

    按钮平时半透明、悬停时高亮（不改变布局，避免错位跳动）。
    """

    MIN_HEIGHT = 56

    def __init__(self, ts: str, track_label: str, speaker: str, text: str, parent=None):
        super().__init__(parent)
        self.setObjectName("root")
        self.speaker = speaker
        self.embedding = None  # 该句声纹，由 on_segments 填入

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(12)

        ts_lbl = QLabel(ts)
        ts_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:13px;")
        ts_lbl.setFixedWidth(62)
        row.addWidget(ts_lbl)

        spk_lbl = QLabel(f"[{track_label}·{speaker}]")
        spk_lbl.setStyleSheet(f"color:{ACCENT}; font-size:15px; font-weight:600;")
        spk_lbl.setFixedWidth(132)
        self.speaker_label = spk_lbl
        row.addWidget(spk_lbl)

        text_lbl = QLabel(text)
        text_lbl.setStyleSheet("font-size:16px;")
        text_lbl.setToolTip(text)  # 全文提示
        self.text_label = text_lbl
        row.addWidget(text_lbl, 1)  # 占满剩余宽度，垂直自然居中

        # 按钮一直占位（垂直居中），平时半透明，悬停时由 enterEvent 高亮
        self.btn_name = QPushButton("命名")
        self.btn_fix = QPushButton("修正")
        for b in (self.btn_name, self.btn_fix):
            b.setFixedSize(50, 26)
            b.setStyleSheet(
                f"QPushButton{{background:#334155;color:{TEXT};border:1px solid #475569;"
                "border-radius:5px;padding:0px;font-size:12px;}"
            )
        row.addWidget(self.btn_name)
        row.addWidget(self.btn_fix)
        self._buttons = (self.btn_name, self.btn_fix)
        self._set_buttons_visible(False)  # 平时透明，hover 才显现（占位不变，布局不跳）

    def _set_buttons_visible(self, show: bool):
        """用颜色/边框模拟显隐，按钮始终占位，避免布局跳动错位。"""
        for b in self._buttons:
            if show:
                b.setStyleSheet(
                    f"QPushButton{{background:#475569;color:{TEXT};border:1px solid #64748b;"
                    "border-radius:5px;padding:0px;font-size:12px;}"
                )
            else:
                b.setStyleSheet(
                    "QPushButton{background:transparent;color:transparent;"
                    "border:1px solid transparent;border-radius:5px;padding:0px;font-size:12px;}"
                )

    def sizeHint(self):
        """保证行高足够显示放大字号。"""
        hint = super().sizeHint()
        from PySide6.QtCore import QSize
        return QSize(max(hint.width(), 400), max(hint.height(), self.MIN_HEIGHT))

    def enterEvent(self, event):
        """鼠标移入：按钮显现。"""
        self._set_buttons_visible(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        """鼠标移出：按钮隐去。"""
        self._set_buttons_visible(False)
        super().leaveEvent(event)

    def set_speaker(self, name: str):
        self.speaker = name
        txt = self.speaker_label.text()
        # 保留 [本地·/远端· 前缀
        prefix = txt.split("·")[0]
        self.speaker_label.setText(f"{prefix}·{name}]")


class _SpeakerItemWidget(QWidget):
    """声纹库列表中的一行：头像 + 姓名 + 状态徽标 + 样本数 + 行内操作按钮。"""

    CARD_HEIGHT = 62  # 固定行高，避免文字被压缩重叠

    def __init__(self, name: str, samples: int, is_auto: bool, frozen: bool = False, parent=None):
        super().__init__(parent)
        self.name = name
        self.setObjectName("root")
        self.setFixedHeight(self.CARD_HEIGHT)
        self.setMinimumWidth(440)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(10)

        # 圆形首字母头像
        avatar = QLabel(name[:1].upper())
        avatar.setFixedSize(34, 34)
        avatar.setAlignment(Qt.AlignCenter)
        avatar.setStyleSheet(
            f"background:{PRIMARY}; color:#fff; border-radius:17px;"
            "font-weight:700; font-size:16px;"
        )
        row.addWidget(avatar)

        # 姓名 + 徽标（两行分开，给足行距）
        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(6)
        self.name_label = QLabel(name)
        self.name_label.setFixedHeight(20)
        self.name_label.setStyleSheet("font-weight:600; font-size:13px;")
        info.addWidget(self.name_label)
        if frozen:
            badge = QLabel("● 已冻结（不学习与修正）")
            badge.setStyleSheet("color:#a78bfa; font-size:11px;")
        elif is_auto:
            badge = QLabel("● 待确认姓名")
            badge.setStyleSheet("color:#fbbf24; font-size:11px;")
        else:
            badge = QLabel("● 已确认")
            badge.setStyleSheet(f"color:{SUCCESS}; font-size:11px;")
        badge.setFixedHeight(16)
        info.addWidget(badge)
        info.addStretch(1)
        row.addLayout(info, 1)

        sample_lbl = QLabel(f"{samples} 段样本")
        sample_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px;")
        sample_lbl.setAlignment(Qt.AlignVCenter)
        row.addWidget(sample_lbl)

        def small_btn(text: str, color: str = TEXT, bg: str = "#334155", border: str = "#475569"):
            b = QPushButton(text)
            b.setFixedSize(52, 28)
            b.setStyleSheet(
                f"QPushButton{{background:{bg};color:{color};"
                f"border:1px solid {border};border-radius:6px;padding:0px;font-size:12px;}}"
            )
            return b

        self.btn_freeze = small_btn("解冻" if frozen else "冻结",
                                    "#a78bfa" if frozen else TEXT)
        row.addWidget(self.btn_freeze)
        self.btn_fix = small_btn("纠正", ACCENT, "#0e7490", "#0e7490")
        row.addWidget(self.btn_fix)
        self.btn_edit = small_btn("改名")
        row.addWidget(self.btn_edit)
        self.btn_del = small_btn("删除", "#ffffff", DANGER, DANGER)
        row.addWidget(self.btn_del)


class _FixDialog(QDialog):
    """误识别纠正：查看某人样本，移除误并入的样本或转给正确的人。

    场景：A 的声音被误匹配成库里的 B，B 的质心被 A 的样本污染。
    在这里把那条误并入的样本从 B 移除，或转给 A（不存在则新建）。
    """

    def __init__(self, store: VoiceprintStore, name: str, parent=None):
        super().__init__(parent)
        self.store = store
        self.name = name
        self.setWindowTitle(f"误识别纠正 · {name}")
        self.resize(480, 420)
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        layout.addWidget(section_label(f"「{self.name}」的声纹样本"))
        layout.addWidget(hint_label(
            "选中一条样本，可将其移除（剔除误并入）或转给另一位说话人。"
            "操作后双方的声纹质心会立即重算。"
        ))

        self.sample_list = QListWidget()
        layout.addWidget(self.sample_list)
        self._refresh_samples()

        # 目标姓名（转移用）
        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText("转入对象姓名（不存在则新建，如：张三）")
        layout.addWidget(self.target_edit)

        row = QHBoxLayout()
        self.btn_remove = QPushButton("移除选中样本")
        self.btn_remove.setObjectName("danger")
        self.btn_reassign = QPushButton("转给上框姓名")
        self.btn_reassign.setObjectName("primary")
        row.addWidget(self.btn_remove)
        row.addWidget(self.btn_reassign)
        row.addStretch(1)
        layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.btn_remove.clicked.connect(self.on_remove)
        self.btn_reassign.clicked.connect(self.on_reassign)

    def _refresh_samples(self):
        self.sample_list.clear()
        samples = self.store.get_samples(self.name)
        for i, _ in enumerate(samples, 1):
            self.sample_list.addItem(f"样本 {i}")

    def _selected_index(self) -> int | None:
        row = self.sample_list.currentRow()
        return row if row >= 0 else None

    def on_remove(self):
        idx = self._selected_index()
        if idx is None:
            QMessageBox.information(self, "提示", "请先选中一条样本")
            return
        if self.store.remove_sample(self.name, idx):
            self._refresh_samples()
            QMessageBox.information(self, "完成", "样本已移除，声纹质心已重算")

    def on_reassign(self):
        idx = self._selected_index()
        target = self.target_edit.text().strip()
        if idx is None:
            QMessageBox.information(self, "提示", "请先选中一条样本")
            return
        if not target:
            QMessageBox.information(self, "提示", "请填写转入对象姓名")
            return
        if self.store.reassign_sample(self.name, idx, target):
            self._refresh_samples()
            QMessageBox.information(self, "完成", f"样本已转给「{target}」，双方质心已重算")
        else:
            QMessageBox.warning(self, "失败", "操作失败，请检查姓名与样本")


class _VoiceprintDialog(QDialog):
    """声纹库管理对话框：列表式管理（搜索 / 改名 / 删除 / 注册）。"""

    def __init__(self, store: VoiceprintStore, device: str, config: dict, parent=None,
                 rename_callback=None):
        super().__init__(parent)
        self.setWindowTitle("声纹库 · 说话人管理")
        self.resize(560, 520)
        self.store = store
        self.device = device
        self.config = config
        # 外部（MainWindow）提供的统一改名入口：同时更新声纹库 + 历史记录
        self.rename_callback = rename_callback
        self._worker: _RegisterWorker | None = None
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        # 标题行 + 人数统计
        head = QHBoxLayout()
        head.addWidget(section_label("说话人列表"))
        head.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setStyleSheet(f"color:{TEXT_DIM}; font-size:12px;")
        head.addWidget(self.count_label)
        layout.addLayout(head)

        # 搜索框
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("🔍 搜索姓名…")
        self.search_edit.textChanged.connect(self.refresh)
        layout.addWidget(self.search_edit)

        # 列表（每项为卡片 widget）
        self.list_widget = QListWidget()
        self.list_widget.setMinimumHeight(160)
        self.list_widget.setSpacing(4)  # 卡片之间留空隙
        from PySide6.QtCore import Qt
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # 禁止横向滚动
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.list_widget)

        # 注册区：折叠式分组
        register_box = QGroupBox("＋ 新增说话人")
        rb = QVBoxLayout(register_box)
        rb.setSpacing(8)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("输入姓名，如：张三")
        rb.addWidget(self.name_edit)
        reg_row = QHBoxLayout()
        self.btn_file = QPushButton("从 WAV 文件注册")
        self.btn_file.setObjectName("secondary")
        self.btn_mic = QPushButton("用麦克风录制注册")
        self.btn_mic.setObjectName("primary")
        reg_row.addWidget(self.btn_file)
        reg_row.addWidget(self.btn_mic)
        rb.addLayout(reg_row)
        layout.addWidget(register_box)

        # 提示
        self.hint = hint_label(
            "会议中识别到的新说话人会自动入库（占位名），点行内「改名」或双击转写句子即可改成真实姓名，"
            "声纹库与历史记录自动同步。"
        )
        layout.addWidget(self.hint)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self.btn_file.clicked.connect(self.on_file)
        self.btn_mic.clicked.connect(self.on_mic)
        self.refresh()

    def refresh(self):
        """按搜索词过滤并重建列表卡片。"""
        keyword = self.search_edit.text().strip()
        all_items = self.store.list()
        shown = [x for x in all_items if keyword in x["name"]]
        self.count_label.setText(f"{len(shown)} / {len(all_items)} 人")
        self.list_widget.clear()
        for item in shown:
            row_item = QListWidgetItem(self.list_widget)
            widget = _SpeakerItemWidget(
                item["name"], item["samples"], bool(item.get("auto")),
                bool(item.get("frozen")),
            )
            row_item.setSizeHint(widget.sizeHint())
            self.list_widget.addItem(row_item)
            self.list_widget.setItemWidget(row_item, widget)
            # 行内按钮：绑定该行姓名
            nm = item["name"]
            widget.btn_edit.clicked.connect(lambda checked=False, n=nm: self._rename_name(n))
            widget.btn_del.clicked.connect(lambda checked=False, n=nm: self.on_delete(n))
            widget.btn_freeze.clicked.connect(lambda checked=False, n=nm: self._toggle_freeze(n))
            widget.btn_fix.clicked.connect(lambda checked=False, n=nm: self._open_fix_dialog(n))

    def _toggle_freeze(self, name: str):
        """冻结/解冻某人：冻结后不再并入新样本，防止误匹配继续污染。"""
        frozen = self.store.is_frozen(name)
        self.store.set_frozen(name, not frozen)
        self.refresh()

    def _open_fix_dialog(self, name: str):
        """打开误识别纠正对话框：移除误并入的样本 / 转移给其他人。"""
        dlg = _FixDialog(self.store, name, self)
        if dlg.exec() == QDialog.Accepted:
            self.refresh()

    def _on_item_clicked(self, item):
        """点列表项时把姓名带入上方输入框，方便批量注册样本。"""
        row = self.list_widget.row(item)
        widget = self.list_widget.itemWidget(item)
        if widget:
            self.name_edit.setText(widget.name)

    def _rename_name(self, old: str):
        """对指定姓名执行改名（供行内按钮调用）。"""
        from PySide6.QtWidgets import QInputDialog
        new, ok = QInputDialog.getText(self, "重命名", f"把「{old}」改为：", text=old)
        if ok and new.strip():
            new = new.strip()
            if self.rename_callback:
                success = self.rename_callback(old, new)
            else:
                success = self.store.rename(old, new)
            if success:
                self.refresh()
            else:
                QMessageBox.warning(self, "重命名失败", "目标姓名可能已被其他人占用")

    def _current_name(self) -> str | None:
        """返回列表当前选中项的姓名；未选中返回 None。"""
        row = self.list_widget.currentRow()
        items = self.store.list()
        return items[row]["name"] if 0 <= row < len(items) else None

    def on_file(self):
        """选择 WAV/MP3 文件并注册当前输入的姓名。"""
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请先填写姓名")
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择语音样本", "", "WAV 音频 (*.wav *.mp3)")
        if not path:
            return
        self._start_register(name, "file", wav_path=path)

    def on_mic(self):
        """用麦克风录制样本并注册当前输入的姓名。"""
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请先填写姓名")
            return
        self._start_register(name, "mic")

    def _start_register(self, name: str, source: str, wav_path: str = ""):
        """启动一个注册后台线程（同时只允许一个进行中）。"""
        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, "提示", "正在注册中，请稍候")
            return
        self.hint.setText("处理中…")
        self._worker = _RegisterWorker(name, source, wav_path, self.device, config=self.config)
        self._worker.status.connect(lambda s: self.hint.setText(s))
        self._worker.done.connect(self._on_register_done)
        self._worker.start()

    @Slot(str, object)
    def _on_register_done(self, name: str, emb):
        """注册完成回调：把声纹写入库并刷新列表。"""
        if emb is None:
            QMessageBox.warning(self, "注册失败", "未能提取声纹，请检查音频是否清晰（建议 3 秒以上人声）")
            self.hint.setText("注册失败")
            return
        added = self.store.register(name, emb)
        self.refresh()
        self.hint.setText(f"注册成功：{name}（{'新增' if added else '已更新样本'}）")
        QMessageBox.information(self, "完成", self.hint.text())

    def on_delete(self, name: str = ""):
        """删除指定（或当前选中）说话人，需二次确认。"""
        if not name:
            item = self.list_widget.currentItem()
            widget = self.list_widget.itemWidget(item) if item else None
            name = widget.name if widget else ""
        if not name:
            QMessageBox.information(self, "提示", "请先在列表中选择一个人")
            return
        if QMessageBox.question(self, "确认", f"删除 {name} 的声纹？") == QMessageBox.Yes:
            self.store.delete(name)
            self.refresh()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("声阐 · 实时转写与说话人识别")
        self.resize(1100, 760)
        self._worker: _SessionWorker | None = None
        self._log_file = None
        # 转写行记录：[(显示名, 声纹向量)]，与界面每一行一一对应，用于转写内修正
        self._transcript_records: list[tuple[str, Any]] = []
        self._pending_embeddings: list = []  # on_segments 暂存，on_transcript 按序绑定
        # 启动时读取唯一配置源；UI 上的设备/音源选择在运行时覆盖对应项。
        self.config = load_config()
        vp_cfg = self.config.get("voiceprint", {})
        self._history_dir = Path.cwd()  # meeting_*.log 所在目录
        from .local_models import SPK_MODEL_ID
        self.voiceprints = VoiceprintStore(
            resolve_path(vp_cfg.get("path", "voiceprints.json")),
            threshold=float(vp_cfg.get("threshold", 0.5)),
            model_id=SPK_MODEL_ID,
        )
        # 旧声纹库与新声纹模型不兼容：先备份旧库、建新库，稍后异步提示用户
        self._migration_notice = ""
        if self.voiceprints.model_mismatch:
            old = self.voiceprints.path
            backup = old.with_name("voiceprints_campp_backup.json")
            try:
                if not backup.exists():
                    old.rename(backup)
                self._migration_notice = (
                    "声纹模型已升级为 ERes2NetV2，旧的声纹库（CAM++）向量空间不同，无法继续使用。\n\n"
                    f"旧库已备份为 {backup.name}，新的识别结果会写入全新声纹库。\n"
                    "请重新注册参会人（或在会议中让系统自动入库）。"
                )
            except Exception as exc:  # noqa: BLE001
                self._migration_notice = (
                    f"声纹库模型不兼容，但自动备份失败：{exc}\n"
                    "请手动删除 voiceprints.json 后重启（旧数据将无法使用）。"
                )
            self.voiceprints = VoiceprintStore(
                old, threshold=float(vp_cfg.get("threshold", 0.5)), model_id=SPK_MODEL_ID
            )
        self._build_ui()
        # 主界面构建完成后再异步弹提示，避免阻塞窗口出现
        if self._migration_notice:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(300, self._show_migration_notice)

    def _show_migration_notice(self):
        """显示声纹库迁移提示（主界面显示后异步弹出）。"""
        QMessageBox.warning(self, "声纹库已更新", self._migration_notice)

    # --------------------------------------------------------------------- UI
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        # ---------- 头部：标题 + 状态徽标 ----------
        header = QHBoxLayout()
        title, subtitle = title_label(
            "声阐 ShengChan", "实时语音识别 · 说话人分离 · 声纹命名"
        )
        htext = QVBoxLayout()
        htext.setSpacing(0)
        htext.addWidget(title)
        htext.addWidget(subtitle)
        header.addLayout(htext)
        header.addStretch(1)
        self.status_badge = badge_label("● 就绪")
        header.addWidget(self.status_badge)
        layout.addLayout(header)

        # ---------- 会话控制卡片 ----------
        ctrl = QGroupBox("会话控制")
        cl = QHBoxLayout(ctrl)
        cl.setSpacing(10)

        cl.addWidget(QLabel("设备"))
        self.device_combo = QComboBox()
        device_options = ["auto", "cuda", "cpu"] + [d for d in available_devices() if d == "mps"]
        self.device_combo.addItems(device_options)
        # 用配置文件里的设备作为初始值；若配置值不在列表中，回退到 auto
        configured_device = self.config.get("asr", {}).get("device", "auto")
        self.device_combo.setCurrentText(
            configured_device if configured_device in device_options else "auto"
        )
        cl.addWidget(self.device_combo)

        cl.addSpacing(8)
        self.mic_chk = QCheckBox("麦克风（本地）")
        self.mic_chk.setChecked(True)
        self.sys_chk = QCheckBox("系统音（远端）")
        self.sys_chk.setChecked(True)
        cl.addWidget(self.mic_chk)
        cl.addWidget(self.sys_chk)

        cl.addStretch(1)
        self.start_btn = QPushButton("开始会议")
        self.start_btn.setObjectName("primary")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setEnabled(False)
        self.vp_btn = QPushButton("声纹库 / 说话人管理")
        self.vp_btn.setObjectName("secondary")
        cl.addWidget(self.start_btn)
        cl.addWidget(self.stop_btn)
        cl.addWidget(self.vp_btn)
        layout.addWidget(ctrl)

        # 硬件信息提示
        self.device_label = hint_label("硬件：" + describe())
        layout.addWidget(self.device_label)

        # ---------- 主体：转写 + 日志 ----------
        splitter = QSplitter(Qt.Horizontal)
        # 左侧：转写结果区（带小标题）
        left = QWidget()
        left.setObjectName("root")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)
        ll.addWidget(section_label("实时转写"))
        self.transcript = QListWidget()
        self.transcript.setSpacing(2)
        from PySide6.QtCore import Qt as _Qt
        self.transcript.setHorizontalScrollBarPolicy(_Qt.ScrollBarAlwaysOff)
        # 行内按钮操作，不需要选中/焦点高亮（否则点击行会出现蓝框）
        self.transcript.setSelectionMode(QListWidget.NoSelection)
        self.transcript.setFocusPolicy(_Qt.NoFocus)
        self.transcript.setMouseTracking(True)
        empty = QListWidgetItem("转写结果会显示在这里，例如：[本地·张三] 你好，我们开始吧。")
        empty.setFlags(empty.flags() & ~_Qt.ItemIsSelectable)
        self.transcript.addItem(empty)
        ll.addWidget(self.transcript)
        splitter.addWidget(left)

        # 右侧：状态日志区
        right = QWidget()
        right.setObjectName("root")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        rl.addWidget(section_label("运行日志"))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumWidth(360)
        rl.addWidget(self.log)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        self.start_btn.clicked.connect(self.on_start)
        self.stop_btn.clicked.connect(self.on_stop)
        self.vp_btn.clicked.connect(self.on_voiceprints)

    # ------------------------------------------------------- speaker renaming
    def rename_speaker_everywhere(self, old: str, new: str) -> bool:
        """统一改名入口：同步更新声纹库 + 当前转写列表 + 所有历史日志。"""
        new = new.strip()
        if not new or old == new:
            return False
        if not self.voiceprints.rename(old, new):
            return False
        # 更新当前转写列表里每一行的说话人标签
        for i in range(self.transcript.count()):
            w = self.transcript.itemWidget(self.transcript.item(i))
            if isinstance(w, _TranscriptItemWidget) and w.speaker == old:
                w.set_speaker(new)
        # 同步记录里的名字
        self._transcript_records = [
            (new if n == old else n, emb) for n, emb in self._transcript_records
        ]
        log_text = self.log.toPlainText()
        if old in log_text:
            self.log.setPlainText(log_text.replace(old, new))
        count = self._rewrite_history_logs(old, new)
        self._append_log(f"说话人改名成功：{old} → {new}（已同步 {count} 个历史文件）")
        return True

    def _rewrite_history_logs(self, old: str, new: str) -> int:
        """把所有 meeting_*.log 里的 `old` 替换为 `new`，返回改写的文件数。"""
        changed = 0
        try:
            for path in sorted(self._history_dir.glob("meeting_*.log")):
                try:
                    text = path.read_text(encoding="utf-8")
                    if old not in text:
                        continue
                    path.write_text(text.replace(old, new), encoding="utf-8")
                    changed += 1
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass
        return changed

    def _on_transcript_name(self, idx: int):
        """转写行「命名」按钮：给该行说话人改名（全局改名，历史同步）。"""
        if idx < 0 or idx >= self.transcript.count():
            return
        w = self.transcript.itemWidget(self.transcript.item(idx))
        if not isinstance(w, _TranscriptItemWidget):
            return
        old = w.speaker
        from PySide6.QtWidgets import QInputDialog
        new, ok = QInputDialog.getText(self, "重命名", f"把「{old}」改为：", text=old)
        if ok and new.strip():
            if not self.rename_speaker_everywhere(old, new.strip()):
                QMessageBox.warning(self, "改名失败", "声纹库中没有此人，或新姓名已被占用")

    def _on_transcript_fix(self, idx: int):
        """转写行「修正」按钮：把这句的声纹转给正确的人。"""
        if idx < 0 or idx >= self.transcript.count():
            return
        w = self.transcript.itemWidget(self.transcript.item(idx))
        if not isinstance(w, _TranscriptItemWidget):
            return
        self._reattribute_line(w.speaker, w.embedding, idx)

    def _reattribute_line(self, old: str, emb, line_idx: int):
        """把某句误判给 old 的声纹，转移到正确的人（新建或并入已有）。

        这是「实时转写里修正」的核心：把错误样本从 old 的声纹库条目里移除，
        加到用户指定的正确人，从而同时修正当前显示与声纹库。
        """
        from PySide6.QtWidgets import QInputDialog
        target, ok = QInputDialog.getText(
            self, "修正说话人", f"这句话实际是谁说的？（当前显示为「{old}」）",
            text="",
        )
        if not ok or not target.strip():
            return
        target = target.strip()
        if target == old:
            return
        moved = False
        if emb is not None:
            # 在 old 的样本里找到与这句声纹最相近的一条并转移
            sidx = self.voiceprints.find_sample(old, emb)
            if sidx is not None:
                moved = self.voiceprints.reassign_sample(old, sidx, target)
        if not moved:
            # 没有对应声纹（例如短句）：仅在显示层把这行改成 target
            self._replace_transcript_line(line_idx, old, target)
            QMessageBox.information(
                self, "已修正显示",
                "该句无可用声纹样本，已改显示名；如需同步声纹库，请在声纹库用「纠正」处理。",
            )
            return
        # 声纹已转移：同步更新显示、历史日志，并刷新该行记录
        self._replace_transcript_line(line_idx, old, target)
        self._rewrite_history_logs(old, target)
        if 0 <= line_idx < len(self._transcript_records):
            self._transcript_records[line_idx] = (target, emb)
        self._append_log(f"说话人修正：第 {line_idx + 1} 句 {old} → {target}（声纹已转移）")

    def _replace_transcript_line(self, idx: int, old: str, new: str):
        """只替换转写列表第 idx 行的说话人名（不动其它行）。"""
        if idx < 0 or idx >= self.transcript.count():
            return
        w = self.transcript.itemWidget(self.transcript.item(idx))
        if isinstance(w, _TranscriptItemWidget) and w.speaker == old:
            w.set_speaker(new)

    # ------------------------------------------------------------------ slots
    def _set_status(self, text: str, color: str = TEXT_DIM):
        """更新右上角状态徽标的文字与颜色。"""
        self.status_badge.setText(text)
        self.status_badge.setStyleSheet(
            f"color: {color}; border-color: {color};"
        )

    def _append_log(self, text: str):
        """追加一条带时间戳的状态日志（同时写入当次日志文件）。"""
        ts = datetime.now().strftime("%H:%M:%S")
        self.log.appendPlainText(f"[{ts}] {text}")
        if self._log_file:
            self._log_file.write(f"[{ts}] {text}\n")
            self._log_file.flush()

    @Slot(object)
    def on_segments(self, pairs: list):
        """把声纹向量挂到刚加入的转写行（与 on_transcript 按序对应）。"""
        # pairs 与紧随其后的 on_transcript 一一对应；先暂存，等行加入后按顺序绑定
        self._pending_embeddings = list(pairs)

    @Slot(str)
    def on_transcript(self, text: str):
        """显示一条转写结果卡片（带命名/修正按钮），同时写入日志。"""
        ts = datetime.now().strftime("%H:%M:%S")
        # 去掉开场的占位提示项
        if self.transcript.count() == 1 and self.transcript.item(0).text().startswith("转写结果会显示"):
            self.transcript.clear()

        # 解析 [本地·说话人] 或 [远端·说话人] 前缀
        import re
        m = re.match(r"\[(本地|远端)·([^\]]+)\]\s*(.*)", text)
        if m:
            track_label, speaker, body = m.group(1), m.group(2), m.group(3)
        else:
            track_label, speaker, body = "本地", "未知", text

        from PySide6.QtCore import QSize
        item = QListWidgetItem(self.transcript)
        w = _TranscriptItemWidget(ts, track_label, speaker, body)
        # 显式给足高度：字号放大后正文可能换行，sizeHint 在加入列表前算不准
        item.setSizeHint(QSize(max(w.sizeHint().width(), 500), 64))
        self.transcript.addItem(item)
        self.transcript.setItemWidget(item, w)
        w.text_label.setToolTip(body)  # 全文悬浮提示
        # 绑定行内按钮（用 lambda 捕获当前行号）
        idx = self.transcript.count() - 1
        w.btn_name.clicked.connect(lambda checked=False, i=idx: self._on_transcript_name(i))
        w.btn_fix.clicked.connect(lambda checked=False, i=idx: self._on_transcript_fix(i))

        # 绑定该行声纹（按待绑定队列顺序）
        emb = None
        if getattr(self, "_pending_embeddings", None):
            name, emb = self._pending_embeddings.pop(0)
            w.embedding = emb
        self._transcript_records.append((speaker, emb))
        self.transcript.scrollToBottom()

        if self._log_file:
            self._log_file.write(f"[{ts}] {text}\n")
            self._log_file.flush()

    @Slot(str)
    def on_status(self, text: str):
        """把后台状态文本转发到日志面板，并同步状态徽标。"""
        self._append_log(text)
        if "模型就绪" in text or "启动" in text and "采集" in text:
            self._set_status("● 录制中", DANGER)
        elif "会话已停止" in text:
            self._set_status("● 已停止", TEXT_DIM)
        elif "识别失败" in text or "启动失败" in text or "失败" in text:
            self._set_status("● 异常", DANGER)

    def on_start(self):
        """按当前选项创建并启动一场会议会话。"""
        if self._worker and self._worker.isRunning():
            return
        scfg = self.config.get("session", {})
        opts = SessionOptions(
            device=self.device_combo.currentText(),
            want_mic=self.mic_chk.isChecked(),
            want_system=self.sys_chk.isChecked(),
            chunk_seconds=float(scfg.get("chunk_seconds", 6.0)),
            overlap_seconds=float(scfg.get("overlap_seconds", 1.0)),
            output_dir=str(resolve_path(scfg.get("output_dir", "recordings"))),
            voiceprints=self.voiceprints,
        )
        self.transcript.clear()
        self.log.clear()
        self._transcript_records.clear()  # 与界面行对应的声纹记录
        self._pending_embeddings.clear()
        try:
            self._log_file = open(f"meeting_{datetime.now():%Y%m%d_%H%M%S}.log", "a", encoding="utf-8")
        except Exception:  # noqa: BLE001
            self._log_file = None

        self._worker = _SessionWorker(opts, self.config)
        self._worker.transcript.connect(self.on_transcript)
        self._worker.status.connect(self.on_status)
        self._worker.segments.connect(self.on_segments)
        self._worker.finished.connect(self._on_worker_done)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_status("● 加载模型中…", PRIMARY)
        self._worker.start()

    def on_stop(self):
        """请求停止：只置标志（非阻塞），按钮状态等 worker 结束再恢复。"""
        if self._worker and self._worker.isRunning():
            self._append_log("正在停止…")
            self._set_status("● 停止中…", PRIMARY)
            self.stop_btn.setEnabled(False)  # 防止重复点击，等 _on_worker_done 恢复
            self._worker.request_stop()

    def on_voiceprints(self):
        """打开声纹库管理对话框（改名走统一入口，双向同步）。"""
        dlg = _VoiceprintDialog(
            self.voiceprints, self.device_combo.currentText(), self.config,
            self, rename_callback=self.rename_speaker_everywhere,
        )
        dlg.exec()

    def _on_worker_done(self):
        """会话线程结束后恢复按钮状态并关闭日志文件。"""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._set_status("● 就绪", SUCCESS)
        if self._log_file:
            self._log_file.close()
            self._log_file = None

    def closeEvent(self, event):
        """关闭窗口时先优雅停止会话，避免遗留后台线程。"""
        if self._worker and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(8000)
        event.accept()


def main():
    """程序入口：校验模型 → 必要时下载 → 进入主界面。"""
    app = QApplication(sys.argv)
    apply_theme(app)

    # 启动校验：模型缺失则弹出一次性下载对话框，下载完成才进主界面
    missing = check_all()
    while missing:
        dlg = _DownloadDialog()
        if dlg.exec() != QDialog.Accepted:
            # 用户选择"稍后"：再确认一次是否退出
            if QMessageBox.question(
                None, "提示",
                "未下载模型，程序无法进行语音识别。仍要退出吗？\n"
                "（选择“否”可返回重新下载）",
            ) == QMessageBox.Yes:
                sys.exit(0)
            continue
        missing = check_all()

    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
