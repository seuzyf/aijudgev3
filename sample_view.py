"""生产之外的独立 Qt 工作台。任务使用线程私有的 SQLite 连接。"""

import json
import logging
import sys
from importlib.util import find_spec
import re
import time
from collections import deque
from functools import lru_cache
from contextlib import closing
from pathlib import Path

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt5.QtCore import Qt

from mainForm import STYLE, DropDown, label, glyph, symbol
import sample_store as store
from workbench_data import dataset
from workbench_editor import Editor, ClassificationEditor
from workbench_panels import Options, Compare, action, combo, choose_jobs, job_options, storage_options
from workbench_tasks import ADAPTERS, import_dir, new_job, run_job, prediction
from workbench_models import corners, yolo_line

from workbench_review import reference, shortlist, representatives

# 导入记录保留原来的来源标识。旧库中带框的导入图归入 OBB，已有分类标签仍可在 CLS 查看。
HAS_BOX = "EXISTS(SELECT 1 FROM boxes b WHERE b.hash=s.hash)"
OBB_SCOPE = """(s.kind='OBB' OR (s.kind='失败' AND s.model='benchuang_obb.onnx')
    OR s.model='本地导入 · OBB'
    OR (s.model='本地导入' AND """ + HAS_BOX + "))"
CLS_SCOPE = """(s.kind='CLS' OR (s.kind='失败' AND s.model<>'benchuang_obb.onnx')
    OR s.model='本地导入 · CLS'
    OR (s.model='本地导入' AND (s.label<>'' OR NOT """ + HAS_BOX + ")))"
EXTRA = "其他来源 · 未匹配及异物"
LEGACY = "历史跨类标注"
ALL = "全部样本"
SMART = "智能筛选 · 疑难优先"
CLS_FILTERS = {
    ALL: "1", SMART: "s.label=''", "待分类": "s.label=''",
    "人工 OK": "s.label='OK'", "人工 NG": "s.label='NG'",
    "冲突与相似异判": "reason IN ('冲突','相似异判')",
    "代表图与抽检": "reason IN ('代表','抽检')",
    "相似图": "reason='相似'",
    "已确认误判": "label IN ('OK','NG') AND prediction IN ('OK','NG') AND (label<>prediction OR reason='冲突')",
    "已确认漏放": "label='NG' AND (prediction='OK' OR reason='冲突')",
    "已确认误拦": "label='OK' AND (prediction='NG' OR reason='冲突')",
    "全部已确认": "label IN ('OK','NG')",
    "已跳过": "label='跳过'",
    "未导出": "NOT EXISTS(SELECT 1 FROM releases WHERE releases.hash=s.hash AND label LIKE 'CLS/%')",
    EXTRA: "s.kind IN ('未匹配','异物')",
    LEGACY: "s.label<>'' AND NOT " + CLS_SCOPE,
}
UNCONFIRMED = "NOT EXISTS(SELECT 1 FROM boxes b WHERE b.hash=s.hash AND status IN ('已确认','背景'))"
OBB_FILTERS = {
    ALL: "1", SMART: UNCONFIRMED, "待确认": UNCONFIRMED,
    "未画框": "NOT " + HAS_BOX,
    **{name: f"EXISTS(SELECT 1 FROM boxes b WHERE b.hash=s.hash AND status='{name}')"
       for name in ("草稿", "已确认", "背景")},
    "未导出": "NOT EXISTS(SELECT 1 FROM releases WHERE releases.hash=s.hash AND label NOT LIKE 'CLS/%')",
    EXTRA: "s.kind IN ('未匹配','异物')",
    LEGACY: HAS_BOX + " AND NOT " + OBB_SCOPE +
            " AND NOT EXISTS(SELECT 1 FROM samples native WHERE native.hash=s.hash AND native.kind='OBB')",
}
FIELDS = {
    "料号": "code",
    "封装": "package",
    "位号": "ref",
    "产品型号": "job",
    "工单": "lot",
    "板条码": "board",
    "报错类型": "defect",
    "窗口": "window",
    "判定结果": "result",
    "模型版本": "version",
    "图片编号": "part",
    "目录": "folder",
}


class Task(C.QThread):
    message = C.pyqtSignal(str)

    def __init__(self, owner, fn):
        super().__init__(owner)
        self.path = owner.path
        self.fn = fn
        self.error = ""
        self.paused = False
        self.last = 0

    def progress(self, n, total, text):
        while self.paused and not self.isInterruptionRequested():
            time.sleep(0.1)
        now = time.monotonic()
        if now - self.last > 0.25:
            if not self.last:
                self.start_time = now
            rate = n / max(0.1, now - self.start_time)
            speed = f"   {rate:.1f} 条/s" if rate else ""
            self.message.emit(f'{text[:60]}   {n:,} / {total or "…"}{speed}')
            self.last = now
        return not self.isInterruptionRequested()

    def run(self):
        try:
            with closing(store.connect(self.path)) as db:
                self.result = self.fn(db, self.progress)
        except Exception as exc:
            logging.exception("工作台任务异常")
            self.error = str(exc) or repr(exc)


class SampleModel(C.QAbstractListModel):
    """列表只保留样本编号。缩略图和文字在可见时按需读取。"""
    def __init__(self, dialog):
        super().__init__(dialog)
        self.ids = []
        self.card = lru_cache(maxsize=128)(dialog.card)

    def rowCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.ids)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        sid = self.ids[index.row()]
        if role == Qt.UserRole:
            return sid
        if role in (Qt.ToolTipRole, Qt.AccessibleTextRole):
            return "\n".join(self.card(sid)[1])
        if role == Qt.DisplayRole:
            return str(sid)

    def replace(self, ids):
        self.beginResetModel()
        self.ids = ids
        self.card.cache_clear()
        self.endResetModel()


class CardDelegate(W.QStyledItemDelegate):
    def sizeHint(self, opt, index):
        return self.parent().gridSize()

    def paint(self, painter, opt, index):
        try:
            pix, lines, result = index.model().card(index.data(Qt.UserRole))
        except Exception:
            logging.exception("读取样本卡片失败")
            painter.drawText(opt.rect, Qt.AlignCenter, "读取失败，请刷新")
            return
        painter.save()
        r = opt.rect.adjusted(5, 5, -5, -5)
        host = index.model().parent()
        accent = "#7047bd" if host.obb else "#1d66c3"
        selected = opt.state & W.QStyle.State_Selected
        active = selected or opt.state & W.QStyle.State_MouseOver
        painter.setRenderHint(G.QPainter.Antialiasing)
        painter.setPen(G.QPen(G.QColor(accent if active else "#d6e0ea"), 2 if selected else 1))
        painter.setBrush(G.QColor(("#f2edff" if host.obb else "#e6f2ff") if selected else "white"))
        painter.drawRoundedRect(r, 8, 8)
        image = C.QRect(r.x()+6, r.y()+6, r.width()-12, 146)
        painter.fillRect(image, G.QColor("#f2f5f8"))
        if not pix.isNull():
            size = pix.size().scaled(image.size(), Qt.KeepAspectRatio)
            dest = C.QRect(C.QPoint(), size)
            dest.moveCenter(image.center())
            painter.setRenderHint(G.QPainter.SmoothPixmapTransform)
            painter.drawPixmap(dest, pix)
        else:
            painter.drawText(image, Qt.AlignCenter, "无缩略图")
        font = opt.font
        if selected:
            painter.setPen(Qt.NoPen)
            painter.setBrush(G.QColor(accent))
            x, top = image.left()+5, image.top()+5
            painter.drawRoundedRect(C.QRect(x,top,20,20), 5, 5)
            painter.setPen(G.QPen(G.QColor("white"),2))
            painter.drawPolyline(G.QPolygon([C.QPoint(x+4,top+10),C.QPoint(x+9,top+15),C.QPoint(x+16,top+5)]))
        y = image.bottom()+6
        for i, text in enumerate(lines):
            if i == len(lines)-1:
                y = r.bottom()-32
            font.setPixelSize(13 if i else 14)
            font.setBold(i == 0)
            painter.setFont(font)
            color = "#183956" if not i else "#466078"
            x = r.x()+10
            if i == 0 and result in ("OK", "NG"):
                badge = C.QRect(x,y,60,20)
                painter.setPen(Qt.NoPen)
                painter.setBrush(G.QColor("#e8edf5"))
                painter.drawRoundedRect(badge,4,4)
                painter.setPen(G.QColor("#334c68"))
                painter.drawText(badge, Qt.AlignCenter, "原判 "+result)
                text = text.split(result,1)[1].strip()
                x += 67
            if text.startswith("复测"):
                color = accent
            if i == len(lines)-1:
                status, _, hint = text.partition(" · ")
                fill = {"OK":"#007659", "NG":"#be2544", "已确认":"#6041a6",
                        "草稿":"#885412", "背景":"#355173"}.get(status)
                badge = C.QRect(x-4, y, 98, 26)
                painter.setPen(Qt.NoPen)
                painter.setBrush(G.QColor(fill or "#e9eff6"))
                painter.drawRoundedRect(badge, 5, 5)
                painter.setPen(G.QColor("white" if fill else "#455e79"))
                font.setBold(True)
                painter.setFont(font)
                painter.drawText(badge, Qt.AlignCenter, "人工  " + status)
                x = badge.right()+7
                y += 3
                conflict = (not host.obb and status in ("OK", "NG")
                            and result in ("OK", "NG") and result != status)
                text = "与原判不符" if conflict else hint
                color = "#b24409" if conflict or host.review else "#526880"
                font.setBold(conflict)
                painter.setFont(font)
            painter.setPen(G.QColor(color))
            width = r.right()-x-6
            line = painter.fontMetrics().elidedText(text, Qt.ElideRight, width)
            painter.drawText(C.QRect(x,y,width,20), Qt.AlignVCenter | Qt.AlignLeft, line)
            y += 20
        painter.restore()


class SampleDialog(W.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.path = store.database()
        self.db = store.connect(self.path)
        self.db.create_function("matches", 2, lambda p, s: bool(re.search(p, s or "", re.I)))
        self.finished.connect(lambda: self.db.close())
        # 首次打开时先建队列表，避免刷新与后台索引同时设置 WAL。界面只在本线程查询计数。
        self.spool = store.spool(self.path)
        self.finished.connect(lambda: self.spool.close())
        self.setWindowTitle("AOI   /   AI 工作台")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setStyleSheet(STYLE + """
          QFrame#filters {background:white;border:1px solid #dce1e5;border-radius:7px;}
          QFrame#filters QComboBox,QFrame#filters QLineEdit {padding:4px;}
          QListView#sampleGrid {background:#f3f6f9;border:1px solid #dce1e5;border-radius:7px;}
          QListWidget::item {border:1px solid #e3eaf0;border-radius:6px;padding:3px;}
          QListWidget::item:hover {background:#eef6ff;}
          QListWidget::item:selected {background:#dcecff;color:#122c49;border:2px solid #266bcc;}
          QPushButton#modeTab {padding:9px 18px;font-size:15px;font-weight:bold;border-radius:7px;background:#fff;color:#45617e;border:1px solid #cbd7e2;}
          QPushButton#modeTab:hover {border:1px solid #266aca;}
          QPushButton#modeTab:checked {background:#175ab8;color:white;border-color:#175ab8;}
          QPushButton#modeTab[obb="true"]:checked, QPushButton#autoBox {background:#6842b6;color:white;border:1px solid #6842b6;}
          QPushButton#autoBox {padding:9px 18px;border-radius:6px;font-weight:700;}
          QPushButton#autoBox:hover {background:#51309d;}
          QPushButton#textLink {background:transparent;color:#195ab4;border:none;padding:2px;font-size:13px;}
          QPushButton#bandAction {background:#203b56;color:#e6f7ff;border:1px solid #43617d;padding:4px 12px;border-radius:5px;}
          QPushButton#bandAction:hover {background:#30567a;}
          QPushButton#smart {background:#eff6ff;color:#18559e;border:1px solid #c4dbf8;font-weight:700;padding:7px 6px;}
          QPushButton#smart:checked {background:#d5f4ed;color:#00694d;border-color:#48b796;}
          QPushButton#nav {padding:7px 9px;}
          QFrame#filters QComboBox {padding:4px 24px 4px 8px;border:1px solid #cfdae4;border-radius:5px;}
          QFrame#filters QLineEdit {padding:6px;border:1px solid #cfdae4;border-radius:5px;}
          QFrame#filters QCheckBox {font-size:13px;color:#324f69;}
        """)
        self.resize(1260, 790)
        self.task = None
        self.queue = deque()
        self.last_mark = []
        self.extra = {}
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 12)
        outer.setSpacing(10)
        self.training = None
        self.datasets = {}
        self.mode = "CLS"
        self.saved_views = {}
        self.mode_buttons = {}
        self.cls_tools = []
        self.obb_tools = []
        self.cls_keys = []
        nav = W.QHBoxLayout()
        outer.addLayout(nav)
        nav.setSpacing(6)
        nav.addWidget(glyph("camera", "#155ebe", 25))
        nav.addWidget(label("AI 工作台", "title"))
        nav.addSpacing(18)
        for mode, title in (("CLS", "CLS   分类标注"), ("OBB", "OBB   旋转框标注")):
            b = action(nav, title, self.guard(lambda m=mode: self.switch_mode(m)), "modeTab")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumWidth(155)
            b.setProperty("obb", mode == "OBB")
            self.mode_buttons[mode] = b
        nav.addStretch()
        for text, icon, fn in (
            ("导入图片", "in", self.import_files), ("批量复测", "records", self.submit),
            ("模型对比", "chart", self.compare), ("导出数据集", "out", self.export),
            ("模型训练", "chart", self.open_training),
            ("存储", "settings", lambda: storage_options(self)),
        ):
            if fn == self.open_training and getattr(sys, "frozen", False):
                if not find_spec("training_view") or not Path(sys.executable).with_name("local_train.py").is_file():
                    continue
            b = action(nav, text, self.guard(fn), "nav")
            b.setIcon(G.QIcon(symbol(icon, "#2e5b8b", 16)))
        band = W.QFrame()
        band.setObjectName("band")
        strip = W.QHBoxLayout(band)
        strip.setContentsMargins(18, 10, 18, 10)
        self.summary = label("", "section")
        strip.addWidget(self.summary)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedSize(106, 6)
        self.progress.setTextVisible(False)
        strip.addWidget(self.progress)
        strip.addSpacing(14)
        self.stats = label("", "metric")
        strip.addWidget(self.stats)
        strip.addStretch()
        self.selected_count = label("", "foot")
        strip.addWidget(self.selected_count)
        action(strip, "标注统计", self.guard(self.report), "bandAction")
        outer.addWidget(band)
        body = W.QHBoxLayout()
        outer.addLayout(body, 1)
        side = W.QFrame()
        side.setObjectName("filters")
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidget(side)
        scroll.setFixedWidth(237)
        body.addWidget(scroll)
        left = W.QVBoxLayout(side)
        left.setSpacing(8)
        left.setContentsMargins(13, 12, 13, 12)
        row = W.QHBoxLayout()
        left.addLayout(row)
        row.addWidget(label("样本筛选", "section"), 1)
        action(row, "重置", self.guard(self.reset), "textLink")
        self.smart_button = action(left, "智能筛选   ·   疑难优先", self.smart_toggle, "smart")
        self.smart_button.setCheckable(True)
        self.group = DropDown()
        self.model = DropDown()
        self.device = combo(["全部设备", *ADAPTERS, "导入"])
        self.jobs = DropDown()
        for obj in (self.group, self.device, self.model, self.jobs):
            obj.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            obj.setMinimumHeight(32)
            left.addWidget(obj)
            obj.currentIndexChanged.connect(self.guarded_load)
        self.field = combo(list(FIELDS))
        self.keyword = W.QLineEdit()
        self.keyword.setPlaceholderText("输入关键词或正则表达式")
        left.addWidget(label("检索字段", "key"))
        left.addWidget(self.field)
        left.addWidget(self.keyword)
        self.keyword.editingFinished.connect(self.guarded_load)
        row = W.QHBoxLayout()
        left.addLayout(row)
        action(row, "高级筛选", self.guard(self.filters))
        action(row, "刷新", self.guard(self.refresh))
        self.blind = W.QCheckBox("盲标 · 隐藏模型结果")
        self.blind.toggled.connect(lambda: self.guard(lambda: self.load(preserve=True))())
        left.addWidget(self.blind)
        self.fold = W.QCheckBox("折叠相似疑难图")
        self.fold.setChecked(True)
        self.fold.toggled.connect(self.guarded_load)
        left.addWidget(self.fold)
        left.addStretch()
        row = W.QHBoxLayout()
        left.addLayout(row)
        row.addWidget(label("后台任务", "section"), 1)
        action(row, "续跑", self.guard(self.resume), "textLink")
        self.progress_text = label("空闲")
        self.progress_text.setWordWrap(True)
        left.addWidget(self.progress_text)
        row = W.QHBoxLayout()
        left.addLayout(row)
        self.pause = action(row, "暂停", self.toggle_pause)
        action(row, "取消", self.cancel)
        area = W.QVBoxLayout()
        body.addLayout(area, 1)
        bar = W.QHBoxLayout()
        area.addLayout(bar)
        action(bar, "选中可见", self.select_visible)
        self.cls_tools.extend([
            action(bar, "OK   A", self.guard(lambda: self.mark("OK")), "start"),
            action(bar, "NG   D", self.guard(lambda: self.mark("NG")), "stop"),
            action(bar, "跳过   S", self.guard(lambda: self.mark("跳过"))),
            action(bar, "撤回", self.guard(self.undo)),
        ])
        self.obb_tools.append(action(bar, "自动预标注", self.guard(lambda: self.submit(True)), "autoBox"))
        self.approve = action(bar, "批量确认预标框", self.guard(self.approve_boxes))
        self.obb_tools.append(self.approve)
        self.approve.setToolTip("选择预标注任务并核对选中的框后可批量确认")
        bar.addStretch()
        action(bar, "判定记录", self.guard(self.detail))
        self.open_editor = action(bar, "逐张分类", self.guard(self.editor), "primary")
        self.grid = W.QListView()
        self.grid.setObjectName("sampleGrid")
        self.cards = SampleModel(self)
        self.grid.setModel(self.cards)
        self.grid.setItemDelegate(CardDelegate(self.grid))
        self.grid.setViewMode(W.QListView.IconMode)
        self.grid.setMovement(W.QListView.Static)
        self.grid.setResizeMode(W.QListView.Adjust)
        self.grid.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.grid.setUniformItemSizes(True)
        self.grid.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.grid.setGridSize(C.QSize(236, 290))
        self.grid.setMouseTracking(True)
        self.grid.doubleClicked.connect(lambda idx: self.guard(lambda: self.editor(self.cards.ids[idx.row():]))())
        area.addWidget(self.grid, 1)
        self.empty = label("", "section")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setStyleSheet("background:white;border-radius:8px;color:#627b93;")
        area.addWidget(self.empty, 1)
        footer = W.QHBoxLayout()
        self.tip = label("")
        self.storage = label("", "sub")
        footer.addWidget(self.tip, 1)
        footer.addWidget(self.storage)
        area.addLayout(footer)
        for key, fn in [
            ("A", lambda: self.mark("OK")),
            ("D", lambda: self.mark("NG")),
            ("S", lambda: self.mark("跳过")),
            ("Ctrl+Z", self.undo),
            ("T", self.submit),
            ("Return", self.editor),
        ]:
            shortcut = W.QShortcut(G.QKeySequence(key), self.grid)
            shortcut.setAutoRepeat(False)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.guard(fn))
            if key in ("A", "D", "S", "Ctrl+Z"):
                self.cls_keys.append(shortcut)
        self.grid.selectionModel().selectionChanged.connect(self.update_selection)
        if not self.db.execute("SELECT 1 FROM samples s WHERE "+CLS_SCOPE+" LIMIT 1").fetchone():
            if self.db.execute("SELECT 1 FROM samples s WHERE "+OBB_SCOPE+" LIMIT 1").fetchone():
                self.mode = "OBB"
        self.switch_mode(self.mode)

    @property
    def obb(self):
        return self.mode == "OBB"

    def smart_toggle(self):
        self.group.setCurrentIndex(0 if self.group.currentIndex() == 1 else 1)

    def switch_mode(self, mode):
        if self.group.count():
            if self.mode == mode:
                self.mode_buttons[mode].setChecked(True)
                return
            self.saved_views[self.mode] = (self.group.currentText(), self.device.currentText(),
                                           self.model.currentData(), self.jobs.currentData(),
                                           self.field.currentText(), self.keyword.text(), self.extra,
                                           self.grid.verticalScrollBar().value())
        # 切换时先清掉上一模式的选区，筛选异常时不能继续操作上一批图片。
        self.cards.replace([])
        self.visible_ids = set()
        self.total = 0
        self.mode = mode
        for name, b in self.mode_buttons.items():
            b.setChecked(name == mode)
        for item in self.cls_tools:
            item.setVisible(not self.obb)
        for item in self.obb_tools:
            item.setVisible(self.obb)
        for key in self.cls_keys:
            key.setEnabled(not self.obb)
        self.open_editor.setObjectName("autoBox" if self.obb else "primary")
        self.open_editor.style().unpolish(self.open_editor)
        self.open_editor.style().polish(self.open_editor)
        self.open_editor.setText("打开修框器" if self.obb else "逐张分类")
        self.summary.setStyleSheet("color:#d5c3ff" if self.obb else "color:#91ece4")
        self.progress.setStyleSheet("QProgressBar{background:#324960;border:0;border-radius:3px;}"
                                    "QProgressBar::chunk{border-radius:3px;background:" +
                                    ("#b696fa" if self.obb else "#4cddd0") + ";}")
        self.filter_map = OBB_FILTERS if self.obb else CLS_FILTERS
        group, device, model, job, field, keyword, self.extra, pos = self.saved_views.get(
            mode, (ALL, "全部设备", None, None, "料号", "", {}, 0))
        with C.QSignalBlocker(self.group), C.QSignalBlocker(self.device):
            self.group.clear()
            self.group.addItems(list(self.filter_map))
            self.group.setCurrentText(group)
            self.device.setCurrentText(device)
        self.keyword.setText(keyword)
        self.field.setCurrentText(field)
        self.refresh((model, job))
        self.grid.verticalScrollBar().setValue(pos)

    def update_selection(self):
        n = len(self.grid.selectionModel().selectedIndexes())
        self.selected_count.setText(f"已选  {n:,}  张" if n else "未选中")
        self.approve.setEnabled(bool(n and self.obb and self.jobs.currentData() and not self.blind.isChecked()))

    def guard(self, fn):
        def call(*args):
            try:
                return fn()
            except Exception as e:
                W.QMessageBox.warning(self, "工作台", str(e) or repr(e))

        return call

    def guarded_load(self, *args):
        self.guard(self.load)()

    def reset(self):
        self.extra = {}
        self.keyword.clear()
        for c in (self.jobs, self.model, self.group, self.device):
            with C.QSignalBlocker(c):
                c.setCurrentIndex(0)
        self.load()

    def refresh(self, restore=None):
        store.start_index(self.path)
        self.scope = OBB_SCOPE if self.obb else CLS_SCOPE
        for obj, first, items in [
            (
                self.model,
                "全部模型",
                [(r[0], r[0]) for r in self.db.execute("SELECT DISTINCT model FROM samples s WHERE " + self.scope + " ORDER BY model")],
            ),
            (self.jobs, "全部任务 / 生产记录", choose_jobs(self.db, self.mode)),
        ]:
            prev = obj.currentData() if restore is None else restore[0 if obj is self.model else 1]
            with C.QSignalBlocker(obj):
                obj.clear()
                obj.addItem(first, None)
                for key, name in items:
                    obj.addItem(name, key)
                obj.setCurrentIndex(max(0, obj.findData(prev)))
        self.load(preserve=restore is None)

    def filters(self):
        d = Options(self, "组合筛选")
        for title, k in FIELDS.items():
            d.field(k, title, self.extra.get(k, ""))
        d.field("start", "起始日期 UTC", self.extra.get("start", "")).setPlaceholderText("YYYY-MM-DD")
        d.field("end", "截止日期 UTC", self.extra.get("end", "")).setPlaceholderText("YYYY-MM-DD")
        if not self.obb:
            d.field("low", "OK 最低分", self.extra.get("low", ""))
            d.field("high", "OK 最高分", self.extra.get("high", ""))
        values = d.ask("应用筛选")
        if values is not None:
            self.extra = values
            self.load()

    def query(self):
        group = self.group.currentText()
        terms = [self.filter_map[group]]
        if group not in (LEGACY, EXTRA):
            terms.append(self.scope)
        args = []
        if self.model.currentData():
            terms.append("model=?")
            args.append(self.model.currentData())
        if self.jobs.currentData():
            terms.append("s.id IN (SELECT sample FROM results WHERE job=?)")
            args.append(self.jobs.currentData())
        obs, obs_args = [], []
        if self.device.currentIndex() > 0:
            obs.append("device=?")
            obs_args.append(self.device.currentText())
        if self.keyword.text().strip():
            pattern = self.keyword.text().strip()
            re.compile(pattern)
            obs.append("matches(?, " + FIELDS[self.field.currentText()] + ")")
            obs_args.append(pattern)
        for k, v in self.extra.items():
            if not v:
                continue
            if k in FIELDS.values():
                obs.append(k + " LIKE ?")
                obs_args.append("%" + v + "%")
            elif k in ("low", "high"):
                obs.append("score>=?" if k == "low" else "score<=?")
                obs_args.append(float(v))
            elif k in ("start", "end"):
                obs.append("created>=?" if k == "start" else "created<=?")
                obs_args.append(v if k == "start" else v + " 23:59:59")
        return (" FROM samples s WHERE " + " AND ".join("(" + t + ")" for t in terms),
                args, " AND ".join(obs) or "1", obs_args)

    def load(self, preserve=False):
        try:
            q, args, obs, obs_args = self.query()
        except (re.error, ValueError) as exc:
            self.visible_ids = set()
            self.total = 0
            self.cards.replace([])
            self.review = {}
            self.obs_filter = "1", []
            self.grid.hide()
            self.empty.setText(f"请检查筛选条件或正则表达式\n\n{exc}")
            self.empty.show()
            self.summary.setText(self.mode)
            self.progress.setValue(0)
            self.stats.clear()
            self.tip.clear()
            self.update_selection()
            return
        scroll = self.grid.verticalScrollBar()
        pos = scroll.value() if preserve else 0
        self.review = {}
        self.obs_filter = obs, obs_args
        smart = self.group.currentIndex() == 1
        self.smart_button.setChecked(smart)
        self.fold.setVisible(smart)
        if smart:
            sql = """SELECT (SELECT result FROM results WHERE job=? AND source=o.id) AS replay, o.id,o.sample,o.score,o.threshold,o.note,o.result,s.reason,s.kind
                     FROM observations o JOIN samples s ON s.id=o.sample
                     WHERE s.id IN (SELECT s.id""" + q + ") AND (" + obs + ")"
            ids, best = shortlist(self.db.execute(sql, [self.jobs.currentData(), *args, *obs_args]))
            self.review = representatives(self.db, ids, best, self.fold.isChecked())
            hidden = len(ids) - len(self.review)
            ids = list(self.review)
        else:
            if obs_args:
                q += " AND EXISTS(SELECT 1 FROM observations WHERE sample=s.id AND " + obs + ")"
                args += obs_args
            ids = [r[0] for r in self.db.execute("SELECT s.id" + q + " ORDER BY s.id DESC", args)]
        self.total = len(ids)
        size = self.db.execute("SELECT value FROM totals WHERE key='bytes'").fetchone()[0]
        wait, fail = self.spool.execute("SELECT count(*),count(error) FROM pending").fetchone()
        days = store.settings()["days"]
        remind = ""
        if days and self.db.execute(
            "SELECT 1 FROM images WHERE added<datetime('now',?) LIMIT 1", (f"-{days} days",)
        ).fetchone():
            remind = f"    有超过 {days} 天的原图待归档"
        if self.obb:
            sql = """SELECT coalesce(b.status,'待标'),count(*) FROM samples s LEFT JOIN boxes b USING(hash)
                     WHERE """ + self.scope + " GROUP BY b.status"
            counts = dict(self.db.execute(sql))
            complete = counts.get("已确认", 0) + counts.get("背景", 0)
            categories = ("已确认", "草稿", "背景")
        else:
            counts = dict(self.db.execute("SELECT label,count(*) FROM samples s WHERE "+self.scope+" GROUP BY label"))
            complete = counts.get("OK", 0) + counts.get("NG", 0)
            categories = ("OK", "NG", "跳过")
        total = sum(counts.values())
        self.progress.setValue(round(1000*complete/max(total,1)))
        self.summary.setText(f"{self.mode}    已标注  {complete:,} / {total:,}")
        self.stats.setText("      ".join(f"{k}  {counts.get(k,0):,}" for k in categories))
        self.storage.setText(f"原图  {size/1024**3:.2f} GiB   ·   待索引 {wait-fail}   失败 {fail}" + remind)
        suffix = f"   ·   折叠 {hidden:,} 张相似图" if smart and hidden else ""
        self.tip.setText(f"当前 {self.total:,} 张{suffix}   ·   未选图片时批量任务使用当前筛选结果")
        self.empty.setVisible(not ids)
        self.empty.setText(f"没有匹配的 {self.mode} 样本\n\n调整筛选条件，或导入图片到当前模式")
        self.grid.setVisible(bool(ids))
        self.grid.setGridSize(C.QSize(236, 290 + (20 if self.jobs.currentData() else 0)))
        self.visible_ids = set(ids)
        self.cards.replace(ids)
        self.update_selection()
        self.grid.doItemsLayout()
        scroll.setValue(pos)

    def origin(self, sid):
        clause, args = self.obs_filter
        if sid in self.review:
            clause, args = "o.id=?", [self.review[sid][0]]
        if sid not in self.visible_ids:
            # 比较窗口可以打开当前筛选以外的记录。
            clause, args = "1", []
        return self.db.execute(
            """SELECT s.*,o.id AS source,o.ref,o.code,o.package,o.defect,o.score,o.threshold,
                      o.result,o.note,o.window,o.device,o.created,o.part
               FROM samples s JOIN observations o ON s.id=o.sample
               WHERE s.id=? AND """ + clause + " ORDER BY o.id DESC LIMIT 1", [sid, *args]
        ).fetchone()

    def card(self, sid):
        o = self.origin(sid)
        digest = o["hash"]
        pix = G.QPixmap(str(store.location(self.db, digest, thumb=True)))
        state = self.db.execute("SELECT status,payload FROM boxes WHERE hash=?", (digest,)).fetchone() if self.obb else None
        identity = f"{o['ref'] or o['code'] or '-'}  {o['defect']}  #{sid}"
        result = ""
        if self.blind.isChecked():
            lines = [identity, "盲标模式"]
        else:
            result = o["result"] if o["kind"] == self.mode else ""
            lines = [f"原判 {result}    {identity}", *reference(o)] if result else [
                f"{o['ref'] or o['code'] or o['part']}    #{sid}", o["model"], o["defect"]]

            if result and o["score"] is not None:
                lines.append(f"{o['device']}   窗口 {o['window']}   {o['code']}")
            job = self.jobs.currentData()
            if job:
                r = self.db.execute("SELECT result,score,payload FROM results WHERE job=? AND source=?",
                                    (job, o["source"])).fetchone()
                summary = "无对应记录"
                if r:
                    summary = r[0] or "排队中"
                    if r[1] is not None:
                        summary += f"  {r[1]:.1%}"
                    data = json.loads(r[2] or "{}")
                    if self.obb and data.get("boxes") and data.get("shape") and not pix.isNull():
                        self.draw_boxes(pix, data, "#4bffdf")
                        b = data["boxes"][0]
                        summary = f"{b['name']}  {b['conf']:.1%}"
                lines.append("复测  " + summary)
        if state and not self.blind.isChecked() and not self.jobs.currentData() and not pix.isNull():
            data = json.loads(state["payload"])
            if data.get("boxes") and data.get("shape"):
                self.draw_boxes(pix, data, "#ffda70" if state["status"] == "草稿" else "#49f7c2")
        reason = self.review[sid][1] if sid in self.review else o["reason"]
        status = (state[0] if state else "待标框") if self.obb else (o["label"] or "待分类")
        if reason in ("全量", "CLS", "OBB", "导入"):
            reason = ""
        footer = " · ".join(filter(None, [status,
                                          "" if self.blind.isChecked() else reason, f"×{o['hits']}"]))
        return pix, lines + [footer], result

    @staticmethod
    def draw_boxes(pix, data, color):
        height, width = data["shape"]
        painter = G.QPainter(pix)
        try:
            painter.setRenderHint(G.QPainter.Antialiasing)
            painter.setPen(G.QPen(G.QColor(color), 2))
            for b in data["boxes"]:
                painter.drawPolygon(G.QPolygonF([
                    C.QPointF(x*pix.width()/width, y*pix.height()/height) for x,y in corners(b)
                ]))
        finally:
            painter.end()

    def select_visible(self):
        self.grid.clearSelection()
        rect = self.grid.viewport().rect()
        first = self.grid.indexAt(C.QPoint(1,1))
        start = first.row() if first.isValid() else 0
        for i in range(start, self.total):
            index = self.cards.index(i)
            cell = self.grid.visualRect(index)
            if cell.top() >= rect.height():
                break
            if rect.intersects(cell):
                self.grid.selectionModel().select(index, C.QItemSelectionModel.Select)

    def selected(self):
        return [x.data(Qt.UserRole) for x in self.grid.selectedIndexes()]

    def ids(self):
        result = self.selected() or self.cards.ids
        if not result:
            raise ValueError("请先导入或筛选样本")
        return result

    def editor(self, ids=None, job=None):
        dialog = Editor if self.obb else ClassificationEditor
        dlg = dialog(self, ids or self.ids(), job or self.jobs.currentData(), self.blind.isChecked())
        dlg.exec_()
        dlg.deleteLater()
        self.load(preserve=True)

    def mark(self, value):
        if self.obb:
            raise ValueError("请切换到对应的标注模式")
        ids = self.selected()
        if not ids:
            raise ValueError("请选择需要标注的图片")
        if (
            len(ids) > 1
            and W.QMessageBox.question(
                self,
                "批量确认",
                f"将 {len(ids)} 张图片标记为 {value}？",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        self.last_mark = [
            (sid, self.db.execute("SELECT label FROM samples WHERE id=?", (sid,)).fetchone()[0]) for sid in ids
        ]
        store.annotate(self.db, ids, value)
        self.load(preserve=True)

    def approve_boxes(self):
        if not self.obb:
            raise ValueError("请切换到对应的标注模式")
        ids = self.selected()
        job = self.jobs.currentData()
        if not job or not ids or self.blind.isChecked():
            raise ValueError("请先选择 OBB 任务，关闭盲标，选中已核对的图片。")
        changes = {}
        for sid in ids:
            digest = self.db.execute("SELECT hash FROM samples WHERE id=?", (sid,)).fetchone()[0]
            data = prediction(self.db, sid, job)
            if not data.get("boxes") or data.get("flags") or not data.get("shape"):
                raise ValueError("含异常、多目标或无预测框的图片，请在编辑器中逐张审核。")
            if self.db.execute("SELECT 1 FROM boxes WHERE hash=?", (digest,)).fetchone():
                raise ValueError("已有草稿或人工标注，请在编辑器中逐张修改。")
            for b in data["boxes"]:
                yolo_line(b, data["names"], *reversed(data["shape"]))
            data["auto"] = data["boxes"]
            changes[digest] = json.dumps(data)
        if (
            W.QMessageBox.question(
                self,
                "人工审核",
                f"已核对 {len(changes)} 张图片的框、类别和方向？确认后可用于训练。",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            == W.QMessageBox.Yes
        ):
            with self.db:
                self.db.executemany("INSERT INTO boxes VALUES(?,'已确认',?,CURRENT_TIMESTAMP)", changes.items())
            self.load(preserve=True)

    def undo(self):
        if self.obb:
            raise ValueError("请切换到对应的标注模式")
        if self.last_mark:
            for sid, value in self.last_mark:
                store.annotate(self.db, [sid], value)
            self.last_mark = []
        elif self.selected():
            store.annotate(self.db, self.selected(), "")
        self.load(preserve=True)

    def detail(self):
        if self.blind.isChecked():
            raise ValueError("请先关闭盲标模式")
        if not self.selected():
            raise ValueError("先选择样本")
        sid = self.selected()[0]
        dlg = W.QDialog(self)
        dlg.setWindowTitle("样本判定记录")
        dlg.resize(900, 640)
        layout = W.QVBoxLayout(dlg)
        row = self.db.execute("SELECT * FROM samples WHERE id=?", (sid,)).fetchone()
        imgs = W.QHBoxLayout()
        layout.addLayout(imgs)

        def picture(title, h):
            col = W.QVBoxLayout()
            col.addWidget(label(title, "value"))
            view = W.QLabel()
            view.setPixmap(
                G.QPixmap(str(store.location(self.db, h))).scaled(
                    410, 330, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            col.addWidget(view)
            imgs.addLayout(col)

        picture(f"样本 #{sid}    {row['model']}", row["hash"])
        o = self.db.execute("SELECT * FROM observations WHERE sample=? ORDER BY id LIMIT 1", (sid,)).fetchone()
        if not self.obb and row["prediction"] in ("OK", "NG"):
            for verified in (True, False):
                h = store.comparison(
                    self.db,
                    row["category"],
                    row["feature"],
                    row["prediction"],
                    o["threshold"],
                    confirmed=verified,
                )
                if h and h != row["hash"]:
                    picture("相似参考 · 人工确认" if verified else "相似参考 · AI 预测", h)
                    break
        text = W.QPlainTextEdit()
        text.setReadOnly(True)
        for o in self.db.execute(
            "SELECT * FROM observations WHERE sample=? ORDER BY id DESC LIMIT 100", (sid,)
        ):
            text.appendPlainText(
                f"{o['created']} UTC   {o['device']}   {o['job']}   {o['board']}   {o['folder']}\n"
                f"{o['part']}   {o['ref']}   {o['code']}   {o['package']}   {o['defect']}   窗口 {o['window']}   "
                f"分数 {o['score']}   阈值 {o['threshold']}   {o['result']}   {o['note']}\n"
            )
        layout.addWidget(text)
        dlg.exec_()
        dlg.deleteLater()

    def enqueue(self, fn):
        self.queue.append(fn)
        if not self.task:
            self.start_next()
        else:
            self.tip.setText(f"已排队 {len(self.queue)} 个任务")

    def start_next(self):
        self.task = Task(self, self.queue.popleft())
        self.task.message.connect(self.progress_text.setText)
        self.task.finished.connect(self.done_task)
        self.task.start(C.QThread.LowPriority)

    def done_task(self):
        task, self.task = self.task, None
        self.pause.setText("暂停")
        self.progress_text.setText("任务失败" if task.error else task.result[:55])
        if task.error:
            W.QMessageBox.warning(self, "任务失败", task.error)
        elif "目录 " in task.result:
            root = Path(task.result.split("目录 ", 1)[1])
            if (root / "train").is_dir():
                kind = "OBB" if (root / "data.yaml").is_file() else "CLS"
                self.datasets[kind] = str(root)
                if self.training and not self.training.running and self.training.mode == kind:
                    self.training.fields["data"].setText(str(root))
            W.QMessageBox.information(self, "导出完成", task.result)
        task.deleteLater()
        self.guard(self.refresh)()
        match = re.match(r"任务 #(\d+)", task.result if not task.error else "")
        if match:
            i = self.jobs.findData(int(match[1]))
            if i > 0:
                self.jobs.setCurrentIndex(i)
        if self.queue:
            self.start_next()

    def toggle_pause(self):
        if self.task:
            self.task.paused = not self.task.paused
            self.pause.setText("继续" if self.task.paused else "暂停")

    def cancel(self):
        if self.task:
            self.task.requestInterruption()
        self.queue.clear()

    def open_training(self):
        from training_view import TrainingDialog
        if self.training is None or (not self.training.running and self.training.mode != self.mode):
            if self.training is not None:
                self.training.deleteLater()
            self.training = TrainingDialog(self, self.mode, self.datasets.get(self.mode, ""))
        self.training.showNormal()
        self.training.raise_()
        self.training.activateWindow()

    def reject(self):
        if self.training and self.training.running:
            self.open_training()
            self.tip.setText("请先停止或等待模型训练完成。")
            return
        if self.task:
            self.tip.setText("请先取消或等待后台任务结束。")
            return
        super().reject()

    def import_files(self):
        mode = self.mode
        path = W.QFileDialog.getExistingDirectory(self, f"导入到 {mode} · 选择图片目录")
        if path:
            if (
                self.path.parent == Path(path)
                or self.path.parent in Path(path).parents
                or Path(path) in self.path.parent.parents
            ):
                raise ValueError("不能从样本库内部重复导入")
            self.enqueue(lambda db, p: import_dir(db, path, p, mode))

    def submit(self, obb=False):
        ids = self.ids()
        if obb and not self.obb:
            raise ValueError("自动预标注仅在 OBB 模式中可用")
        options = job_options(self, len(ids), obb, self.mode)
        if not options:
            return
        if options.get("skip"):
            confirmed = {
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM samples JOIN boxes USING(hash) WHERE status IN ('已确认','背景')"
                )
            }
            ids = [s for s in ids if s not in confirmed]
            if not ids:
                raise ValueError("所选图片均已人工确认")

        def run(db, p):
            job = new_job(db, ids, options)
            return run_job(db, job, p)

        self.enqueue(run)

    def resume(self):
        job = self.jobs.currentData()
        if not job:
            raise ValueError("先选择历史任务")
        self.enqueue(lambda db, p: run_job(db, job, p))

    def report(self):
        if not self.obb:
            counts = dict(self.db.execute("SELECT label,count(*) FROM samples s WHERE "+self.scope+" GROUP BY label"))
            W.QMessageBox.information(self, "CLS 分类统计", "\n".join(
                f"{key or '待分类'}    {counts.get(key,0):,} 张" for key in ("", "OK", "NG", "跳过")))
            return
        stats = dict(self.db.execute("SELECT status,count(*) FROM boxes GROUP BY status"))
        direct = changed = 0
        times = []
        for row in self.db.execute("SELECT payload FROM boxes WHERE status='已确认'"):
            data = json.loads(row[0])
            if "seconds" in data:
                times.append(data["seconds"])
            if data.get("auto"):
                if data["auto"] == data["boxes"]:
                    direct += 1
                else:
                    changed += 1
        lines = [
            f"OBB 已确认 {stats.get('已确认',0)}   背景 {stats.get('背景',0)}   草稿 {stats.get('草稿',0)}",
            f"带预测框的确认图中，直接通过 {direct}   修订 {changed}",
            f"本次打开至确认平均用时 {sum(times)/max(1,len(times)):.2f} 秒",
            f"已导出 {self.db.execute('SELECT count(DISTINCT dataset) FROM releases').fetchone()[0]} 个数据集",
        ]
        W.QMessageBox.information(self, "全库统计", "\n".join(lines))

    def compare(self):
        if not choose_jobs(self.db, self.mode):
            raise ValueError("先创建复测任务")
        dlg = Compare(self)
        dlg.exec_()
        dlg.deleteLater()

    def export(self):
        ids = self.ids()
        d = Options(self, f"导出训练集   ·   范围 {len(ids)} 张")
        d.field("kind", "任务格式", ["YOLO", "专用"] if self.obb else ["CLS"])
        if self.obb:
            d.form.addRow(label("专用格式按 labels-器件-方向 分目录。YOLO 保留多目标原类别。"))
        d.field("train", "训练比例 %", 80, 0, 100)
        d.field("val", "验证比例 %", 10, 0, 100)
        if self.obb:
            d.field("rotate", "OBB 离线四向增强（类别按逆时针递增）", False)
        else:
            d.field("balance", "平衡 OK / NG 样本", False)
            d.field("errors", "仅导出已确认错例", False)
        d.field("new", "仅导出该格式未导出的原图", False)
        d.field("folder", "保存位置", "", files="dir")
        opts = d.ask("导出已确认标签")
        if opts:
            if opts["train"] + opts["val"] > 100:
                raise ValueError("训练和验证比例之和不能超过 100%")
            if not opts["folder"] or not Path(opts["folder"]).is_dir():
                raise ValueError("请选择保存目录")
            self.enqueue(lambda db, p: dataset(db, ids, opts["folder"], opts, p))
