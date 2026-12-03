"""界面主题：统一的 QSS 样式表与可复用组件。

设计语言：
    - 深色专业风（适合长时间会议场景），靛蓝主色 + 青色点缀
    - 圆角卡片、柔和阴影、清晰的状态色（录制红 / 就绪绿）
    - 字体优先使用系统中文字体，避免方块字

用法：在 ``QApplication`` 创建后调用 ``apply_theme(app)``。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

# 配色常量（改主题时只需改这里）
BG = "#0f172a"          # 主背景
SURFACE = "#1e293b"     # 卡片/面板背景
SURFACE_2 = "#334155"   # 次级背景
BORDER = "#334155"
TEXT = "#e2e8f0"
TEXT_DIM = "#94a3b8"
PRIMARY = "#6366f1"     # 靛蓝
PRIMARY_HOVER = "#818cf8"
ACCENT = "#22d3ee"      # 青色点缀
DANGER = "#ef4444"      # 录制/停止
SUCCESS = "#10b981"     # 就绪

QSS = f"""
* {{
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background: {BG};
}}
QWidget#root {{
    background: {BG};
}}

/* ---------- 标题 ---------- */
QLabel#appTitle {{
    font-size: 22px;
    font-weight: 700;
    color: {TEXT};
    padding: 2px 0;
}}
QLabel#appSubtitle {{
    font-size: 12px;
    color: {TEXT_DIM};
}}
QLabel#sectionTitle {{
    font-size: 14px;
    font-weight: 600;
    color: {ACCENT};
    padding: 4px 0;
}}
QLabel#hint {{
    color: {TEXT_DIM};
    font-size: 12px;
}}
QLabel#statusBadge {{
    color: {TEXT_DIM};
    font-weight: 600;
    padding: 4px 12px;
    border: 1px solid {BORDER};
    border-radius: 12px;
    background: {SURFACE};
}}

/* ---------- 卡片 ---------- */
QGroupBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 14px;
    padding: 14px 14px 10px 14px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 4px;
    color: {ACCENT};
    font-weight: 600;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background: {SURFACE_2};
    color: {TEXT};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 8px 16px;
    min-height: 20px;
}}
QPushButton:hover {{ background: #475569; }}
QPushButton:pressed {{ background: #1e293b; }}
QPushButton:disabled {{
    color: #64748b;
    background: #1e293b;
    border: 1px solid {BORDER};
}}
QPushButton#primary {{
    background: {PRIMARY};
    color: #ffffff;
    font-weight: 600;
    padding: 9px 22px;
}}
QPushButton#primary:hover:enabled {{ background: {PRIMARY_HOVER}; }}
QPushButton#primary:disabled {{ background: #312e81; color: #a5b4fc; }}
QPushButton#danger {{
    background: {DANGER};
    color: #ffffff;
    font-weight: 600;
    padding: 9px 22px;
}}
QPushButton#danger:hover:enabled {{ background: #f87171; }}
QPushButton#danger:disabled {{ background: #7f1d1d; color: #fca5a5; }}
QPushButton#secondary {{
    background: transparent;
    border: 1px solid {BORDER};
    color: {TEXT};
}}
QPushButton#secondary:hover {{ border-color: {PRIMARY}; color: {PRIMARY_HOVER}; }}

/* ---------- 输入控件 ---------- */
QComboBox, QLineEdit {{
    background: {SURFACE_2};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 20px;
    selection-background-color: {PRIMARY};
}}
QComboBox:hover, QLineEdit:hover {{ border-color: {PRIMARY}; }}
QComboBox::drop-down {{ border: none; }}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    color: {TEXT};
    selection-background-color: {PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
QCheckBox {{
    color: {TEXT};
    spacing: 8px;
    padding: 4px 2px;
}}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER};
    background: {SURFACE_2};
}}
QCheckBox::indicator:checked {{
    background: {PRIMARY};
    border-color: {PRIMARY};
}}

/* ---------- 文本区域 ---------- */
QTextEdit, QPlainTextEdit, QListWidget {{
    background: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 10px;
    selection-background-color: {PRIMARY};
}}
QTextEdit {{ font-size: 14px; line-height: 160%; }}
QPlainTextEdit {{ font-family: Consolas, "Microsoft YaHei", monospace; font-size: 12px; color: {TEXT_DIM}; }}
QListWidget::item {{ padding: 8px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {PRIMARY}; color: #ffffff; }}
QListWidget::item:hover {{ background: {SURFACE_2}; }}

/* ---------- 分隔条 ---------- */
QSplitter::handle {{
    background: {BORDER};
    width: 2px;
    margin: 6px 0;
}}

/* ---------- 滚动条 ---------- */
QScrollBar:vertical {{
    background: {SURFACE}; width: 10px; margin: 0;
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{ background: {SURFACE_2}; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #475569; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

/* ---------- 消息框 ---------- */
QMessageBox {{
    background: {SURFACE};
    color: {TEXT};
}}
QMessageBox QPushButton {{ min-width: 80px; }}
"""


def apply_theme(app) -> None:
    """把主题套用到整个应用。"""
    app.setStyleSheet(QSS)


def title_label(text: str, subtitle: str = "") -> tuple[QLabel, QLabel | None]:
    """构造应用标题与副标题标签（主窗口头部使用）。"""
    main = QLabel(text)
    main.setObjectName("appTitle")
    sub = None
    if subtitle:
        sub = QLabel(subtitle)
        sub.setObjectName("appSubtitle")
    return main, sub


def section_label(text: str) -> QLabel:
    """构造分区小标题标签。"""
    lbl = QLabel(text)
    lbl.setObjectName("sectionTitle")
    return lbl


def hint_label(text: str) -> QLabel:
    """构造灰色提示文字标签。"""
    lbl = QLabel(text)
    lbl.setObjectName("hint")
    lbl.setWordWrap(True)
    return lbl


def badge_label(text: str) -> QLabel:
    """构造状态徽标标签。"""
    lbl = QLabel(text)
    lbl.setObjectName("statusBadge")
    lbl.setAlignment(Qt.AlignCenter)
    return lbl
