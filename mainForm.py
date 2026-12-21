"""AOI 工作站 · 暖纸色、线框图和反色统计带。"""
import logging
import re
from collections import deque
import sys
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets as W
from PyQt5.QtCore import Qt, QPointF, QRectF
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from station_graphics import Gauge, Preview, StationState, symbol
from window_bar import TitleBar

RULE_BOOKS = {'奔创SMTv2': 'benchuangV2.xlsx', '奔创SMT': 'benchuangV4.xlsx'}
INK = '#16293a'
PAPER = '#f3f1ed'
# 运行状态和判定结果共用色义，设备原始图片不套用主题色。
SUCCESS = '#006a4c'
DANGER = '#ad2536'
AMBER = '#8c4c00'
BLUE = '#1756ad'
ACCENTS = ('#51dfdf', '#74afff', '#bb9aff')
STYLE = """
QWidget {font-size:14px; color:#16293a; selection-color:white;selection-background-color:#16293a;}
QWidget#centralwidget,QDialog {background:#f3f1ed;}
QFrame#panel {background:#ffffff; border:1px solid #d8d4d4; border-radius:4px;}
QFrame#head {background:#ffffff;border-bottom:1px solid #dfe3e8;}
QFrame#viewer {background:#091a30;border-radius:8px;}
QFrame#viewer QLabel {color:#d4e7f7;font-size:13px;}
QFrame#viewer QLabel#caption {color:#97d9ff;}
QFrame#journal {background:#fff;border:1px solid #dce1e5;border-radius:8px;}
QLabel#version {font-size:12px;color:#215d9c;background:#e6eef9;border-radius:4px;padding:3px 8px;}
QLabel#path {font-size:14px;color:#25405a;}
QLabel#value {font-size:14px;font-weight:700;color:#114a90;}
QLabel#section {font-size:17px;font-weight:700;}
QLabel#key {font-size:13px;color:#52687b;}
QFrame#band {background:#10243b;border:0;border-radius:8px;}
QFrame#band QLabel {color:#ffffff;}
QFrame#band QLabel#foot {color:#c1d0df;font-size:13px;}
QFrame#band QLabel#metric {font-size:14px;color:#e1eaf4;}
QFrame#band QLabel#number {font-size:32px;font-weight:700;}
QLabel#brand {font-size:17px;font-weight:700;}
QLabel#tag {background:white;border-radius:4px;padding:3px 8px;font-size:12px;}
QLabel#title {font-size:20px;font-weight:700;}
QLabel#muted {color:#53657a;font-size:13px;}
QLabel#hero {font-size:30px;font-weight:700;}
QLabel#sub {font-size:12px;color:#53657a;}
QLabel#caption {font-size:13px;color:#16293a;}
QPushButton,QToolButton {color:#16293a;border:1px solid #bccbd8;background:white;
 border-radius:4px;padding:7px 16px;min-height:18px;}
QPushButton#start,QPushButton#stop,QPushButton#primary {padding:10px 24px;min-height:22px;
 border-radius:8px;font-size:15px;font-weight:700;color:white;}
QPushButton#start {background:#057b58;border-color:#057b58;}
QPushButton#start:hover {background:#006246;}
QPushButton#start:pressed {background:#004934;}
QPushButton#stop {background:#c72e42;border-color:#c72e42;}
QPushButton#stop:hover {background:#ac1e31;}
QPushButton#stop:pressed {background:#8d1225;}
QPushButton#start:disabled {color:#698b80;background:#e1ebe6;border-color:#c6d9d0;}
QPushButton#stop:disabled {color:#a77d82;background:#f1e7e6;border-color:#e1cccd;}
QPushButton#primary {background:#1b62c8;border-color:#1b62c8; padding:7px 21px; border-radius:6px;}
QPushButton#primary:hover {background:#124da5;}
QPushButton#primary:disabled {background:#e2e6eb;color:#748191;border-color:#cfd7df;}
QPushButton#nav {border:none;font-weight:700;padding:7px 14px;border-radius:6px;}
QPushButton#nav::menu-indicator {width:0px;}
QPushButton#compact:hover {border-color:#9bb8d8;}
QPushButton#compact {padding:4px 10px;font-size:13px;border-radius:6px;}
QPushButton:hover,QPushButton#nav:hover {background:#e0ecf8;color:#124da5;}
QPushButton:pressed {background:#d8d4d4;}
QPushButton:disabled {color:#888181;border-color:#c7c2bf;}
QLineEdit,QComboBox,QDateEdit {padding:7px 10px;background:white;border:1px solid #c6c2c0;border-radius:4px;}
QLineEdit:focus,QComboBox:focus,QDateEdit:focus {border:1px solid #1b62c8;}
QComboBox QLineEdit {border:none;padding:0px;}
QComboBox::drop-down,QDateEdit::drop-down {border:none;width:25px;}
QComboBox::down-arrow,QDateEdit::down-arrow {image:none;}
QTableView {background:white;alternate-background-color:#f6f8fa;border:0;selection-background-color:#dcebf9;
 selection-color:#16293a;}
QHeaderView::section {border:none;padding:9px 5px;background:#e7edf3;color:#222222;font-weight:700;}
QPlainTextEdit {border:none;background:transparent;color:#293d52;font-size:13px;}
QMenu {background:#fff; border:1px solid #d8d4d4; padding:5px;}
QMenu::item {padding:8px 22px;}
QMenu::item:selected {background:#f3f1ed;}
QScrollBar:vertical {width:10px;background:#f3f1ed;}
QScrollBar::handle:vertical {background:#b7b1ac;border-radius:4px;min-height:26px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
"""


def label(text, role='muted'):
    widget = W.QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(role)
    if role in ('sub', 'tag'):
        font = widget.font()
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.15)
        widget.setFont(font)
    return widget


def glyph(name, color='#345675', size=18):
    item = W.QLabel()
    item.setPixmap(symbol(name, color, size))
    item.setFixedSize(size, size)
    return item


class PathLabel(W.QLabel):
    """展示首尾路径，完整文本可悬停查看或从右键菜单复制。"""
    def __init__(self, copy_label='复制完整路径'):
        super().__init__()
        self.full = ''
        self.setObjectName('path')
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.setContextMenuPolicy(Qt.ActionsContextMenu)
        self.copy_action = W.QAction(copy_label, self)
        self.copy_action.triggered.connect(lambda: W.QApplication.clipboard().setText(self.full))
        self.addAction(self.copy_action)

    def set_path(self, value):
        self.full = value
        self.setToolTip(value)
        self.setAccessibleName(value)
        self.elide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.elide()

    def elide(self):
        self.setText(self.fontMetrics().elidedText(self.full or '未设置', Qt.ElideMiddle, self.width()))


def button(text, role='', icon_name=None):
    widget = W.QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.PointingHandCursor)
    if icon_name:
        widget.setIcon(QtGui.QIcon(symbol(icon_name)))
        widget.setIconSize(QtCore.QSize(18,18))
    if role in ('start', 'stop'):
        icon = QtGui.QIcon()
        for mode, color in ((QtGui.QIcon.Normal, 'white'),
                            (QtGui.QIcon.Disabled, '#698b80' if role == 'start' else '#a77d82')):
            pix = QtGui.QPixmap(36, 36)
            pix.setDevicePixelRatio(2)
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            if role == 'start':
                painter.drawPolygon(QPolygonF([QPointF(3,2), QPointF(16,9), QPointF(3,16)]))
            else:
                painter.drawRoundedRect(QRectF(3,3,12,12), 1.5, 1.5)
            painter.end()
            icon.addPixmap(pix, mode)
        widget.setIcon(icon)
        widget.setIconSize(QtCore.QSize(18,18))
        widget.setMinimumWidth(144)
    return widget


def panel(horizontal=False, name='panel', pad=16):
    frame = W.QFrame()
    frame.setObjectName(name)
    layout = W.QHBoxLayout(frame) if horizontal else W.QVBoxLayout(frame)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(12)
    return frame, layout


def _chevron(widget):
    p = QPainter(widget)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(widget.width()-15, widget.height()/2)
    p.setPen(QPen(QColor(INK), 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(-4,-2), QPointF(0,2), QPointF(4,-2)]))


class DropDown(W.QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        _chevron(self)


class CalendarField(W.QDateEdit):
    def paintEvent(self, event):
        super().paintEvent(event)
        _chevron(self)


class LogFilter(DropDown):
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.review_mode = None
        self.addItem('仅 INFO · 加载与复判', 'results')
        for level in ('DEBUG', 'INFO', 'WARNING', 'ERROR'):
            self.addItem(level + (' · 全部' if level == 'DEBUG' else ' 及以上'), level)
        self.setToolTip('只改变界面显示，不影响文件记录和错误提示')
        self.currentIndexChanged.connect(self.apply_level)

    def set_review_mode(self, enabled):
        if self.review_mode != enabled:
            self.review_mode = enabled
            self.setVisible(enabled)
            self.setCurrentIndex(0)
            self.apply_level()

    def apply_level(self):
        self.view.set_level(self.currentData() if self.review_mode else 'DEBUG')


class EventLog(W.QPlainTextEdit):
    # 只标记完整的判定词，避免把 NGBuffer、NG.xml 等路径当成判定结果。
    _result = re.compile(r'(?<![a-zA-Z0-9_./\\])(?:AI)?(?:OK|NG)(?![a-zA-Z0-9_./\\])')
    _levels = {'INFO': BLUE, 'WARNING': AMBER, 'ERROR': DANGER, 'CRITICAL': DANGER}

    def __init__(self):
        super().__init__()
        self.recent = deque(maxlen=3000)
        self.minimum = logging.DEBUG
        self.only_info = False
        self.last_level = logging.DEBUG
        self.setUndoRedoEnabled(False)
        self.setTabStopDistance(112)
        self.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        self.formats = {}
        self.stamp = self.style_for('#536c84')
        self.stamp.setFontFamily('Consolas' if sys.platform == 'win32' else 'DejaVu Sans Mono')

    def style_for(self, color, bold=False, background=None):
        key = color, bold, background
        if key not in self.formats:
            style = QtGui.QTextCharFormat()
            style.setForeground(QColor(color))
            if bold:
                style.setFontWeight(QtGui.QFont.Bold)
            if background:
                style.setBackground(QColor(background))
            self.formats[key] = style
        return self.formats[key]

    def accepts(self, level):
        return level == logging.INFO if self.only_info else level >= self.minimum

    def set_level(self, name):
        self.only_info = name == 'results'
        self.minimum = logging.INFO if self.only_info else logging.getLevelName(name)
        self.clear()
        self.render_lines(deque((line for level, line in self.recent if self.accepts(level)), maxlen=300))

    def append_lines(self, lines):
        visible = []
        for line in lines:
            # 回看文件时，异常堆栈续行继承上一条记录的等级。
            if line[23:26] == ' - ':
                level = logging.getLevelName(line[26:].partition(' - ')[0])
                self.last_level = level if isinstance(level, int) else logging.DEBUG
            self.recent.append((self.last_level, line[:1500]))
            if self.accepts(self.last_level):
                visible.append(line)
        if visible:
            self.render_lines(visible)

    def render_lines(self, lines):
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        cursor = QtGui.QTextCursor(self.document())
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.beginEditBlock()
        for line in lines:
            if not cursor.atStart():
                cursor.insertBlock()
            if len(line) <= 26 or line[10:11] != ' ' or line[23:26] != ' - ':
                cursor.insertText(line[:1200], self.style_for(INK))
                continue
            level, _, text = line[26:].partition(' - ')
            cursor.insertText(line[11:23] + '\t', self.stamp)
            color = self._levels.get(level, '#53657a')
            badge = self.style_for('white', True, DANGER) if color == DANGER else self.style_for(color, True)
            cursor.insertText(level, badge)
            style = self.style_for(color if color in (DANGER, AMBER) else '#00747c' if '[心跳]' in text else INK)
            cursor.insertText('\t', style)
            text = text[:1200]
            pos = 0
            if 'OK' in text or 'NG' in text:
                for match in self._result.finditer(text):
                    cursor.insertText(text[pos:match.start()], style)
                    mark = self.style_for(SUCCESS if match[0].endswith('OK') else DANGER, True)
                    cursor.insertText(match[0], mark)
                    pos = match.end()
            cursor.insertText(text[pos:], style)
        cursor.endEditBlock()
        if at_end:
            bar.setValue(bar.maximum())


def result_key(value):
    value = value.strip().upper()
    return {'OK': 'OK', 'AIOK': 'OK', 'NG': 'NG', 'AING': 'NG'}.get(value, '')


def draw_result(p, rect, key):
    """同一套结果标记用于图片说明和历史记录，保留独立的形状提示。"""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    ok = key == 'OK'
    fg = QColor(SUCCESS if ok else DANGER)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor('#d4f5e7' if ok else '#ffe1e5'))
    p.drawRoundedRect(rect, 5, 5)
    p.translate(rect.left(), rect.center().y())
    p.setPen(QPen(fg, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    if ok:
        p.drawPolyline(QPolygonF([QPointF(8,0), QPointF(12,4), QPointF(19,-4)]))
    else:
        p.drawLine(9, -4, 17, 4)
        p.drawLine(9, 4, 17, -4)
    font = p.font()
    font.setPixelSize(14)
    font.setBold(True)
    p.setFont(font)
    p.drawText(QRectF(22, -12, rect.width()-26, 24), Qt.AlignCenter, key)
    p.restore()


class FrameResult(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(68, 26)
        self.set_result('')

    def set_result(self, value):
        self.key = result_key(value)
        self.setAccessibleName(value or '尚无判定')
        self.setVisible(bool(self.key))
        self.update()

    def paintEvent(self, event):
        if self.key:
            draw_result(QPainter(self), QRectF(self.rect()), self.key)


class Metrics(W.QHBoxLayout):
    def __init__(self, query=False):
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.items = []
        strip, band = panel(True, 'band', 0)
        self.addWidget(strip)
        band.setContentsMargins(22, 12, 22, 12)
        band.setSpacing(18)
        for i, title in enumerate(('窗口', '器件', '单板')):
            if i:
                line = W.QFrame()
                line.setFixedWidth(1)
                line.setStyleSheet('background:#334961')
                band.addWidget(line)
            unit = W.QVBoxLayout()
            unit.setSpacing(1)
            name = label(f'0{i+1}    /    报错{title}', 'metric')
            name.setTextFormat(Qt.RichText)
            name.setText(f'<b style="color:{ACCENTS[i]}">0{i+1}</b> &nbsp; / &nbsp; 报错{title}')
            unit.addWidget(name)
            data = W.QHBoxLayout()
            ratio = label('—', 'number')
            unit.addWidget(ratio)
            grid = Gauge(ACCENTS[i], i)
            data.addLayout(unit, 1)
            data.addWidget(grid)
            stack = W.QVBoxLayout()
            stack.setSpacing(2)
            stack.addLayout(data)
            passed = label('判过  0     /     总计  0', 'foot')
            passed.setTextFormat(Qt.RichText)
            passed.setWordWrap(True)
            stack.addWidget(passed)
            task = label('', 'foot')
            task.setVisible(query)
            stack.addWidget(task)
            band.addLayout(stack, 1)
            self.items.append((ratio, passed, grid, task))
        self.previous = None

    def set_motion(self, enabled):
        for _, _, gauge, _ in self.items:
            gauge.set_motion(enabled)

    def display(self, totals, current=None):
        if self.previous == (totals, current):
            return
        self.previous = totals, current
        for i, (ratio, caption, grid, task) in enumerate(self.items):
            total, ok = totals[2*i:2*i+2]
            ratio.setText(f'{ok/total:.2%}' if total else '—')
            caption.setText(
                f'<span style="color:#68edbd">OK &nbsp;{ok:,}</span> &nbsp; '
                f'<span style="color:#ffabb3">未过 &nbsp;{total-ok:,}</span> &nbsp; '
                f'总计 &nbsp;{total:,}')
            caption.setToolTip(f'OK  {ok:,}    未过  {total-ok:,}    总计  {total:,}')
            grid.animate(ok / total if total else 0.)
            if current is not None:
                n, p = current[2*i:2*i+2]
                task.setText(f'当前任务令   {p:,} / {n:,}    {p/n:.2%}' if n else '当前任务令   —')


class Ui_mainWindow:
    def setupUi(self, mainWindow):
        mainWindow.setWindowFlag(Qt.FramelessWindowHint, True)
        mainWindow.setObjectName('mainWindow')
        mainWindow.resize(1192, 804)
        mainWindow.setMinimumSize(920, 640)
        mainWindow.setStyleSheet(STYLE)
        self.centralwidget = W.QWidget()
        self.centralwidget.setObjectName('centralwidget')
        mainWindow.setCentralWidget(self.centralwidget)
        root = W.QVBoxLayout(self.centralwidget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.titleBar = TitleBar(mainWindow)
        bar = self.titleBar.bar
        mark = W.QLabel()
        mark.setPixmap(W.QApplication.windowIcon().pixmap(38,38))
        bar.addWidget(mark)
        bar.addWidget(label('AOI   智能复判系统', 'brand'))
        self.deviceLabel = label('', 'version')
        bar.addWidget(self.deviceLabel, 0, Qt.AlignVCenter)
        bar.addStretch()
        self.sampleShortcut = button('AI 工作台', 'nav')
        bar.addWidget(self.sampleShortcut)
        self.queryShortcut = button('复判记录', 'nav', 'records')
        bar.addWidget(self.queryShortcut)
        settings = button('系统设置', 'nav', 'settings')
        self.menuSystem = W.QMenu(settings)
        settings.setMenu(self.menuSystem)
        bar.addWidget(settings)
        root.addWidget(self.titleBar)
        self.titleBar.add_controls()

        body = W.QVBoxLayout()
        body.setContentsMargins(22, 16, 22, 16)
        body.setSpacing(12)
        root.addLayout(body, 1)
        hero = W.QHBoxLayout()
        hero.setSpacing(26)
        intro = W.QVBoxLayout()
        intro.setContentsMargins(2, 2, 2, 2)
        intro.setSpacing(4)
        self.deviceTitle = label('设备复判', 'hero')
        intro.addWidget(self.deviceTitle)
        self.runLabel = StationState()
        self.state = self.runLabel.caption
        intro.addWidget(self.runLabel)
        intro.addStretch()
        self.imagePathLabel = PathLabel()
        self.resultPathLabel = PathLabel()
        for icon, name, field in [('in','图片路径',self.imagePathLabel), ('out','结果路径',self.resultPathLabel)]:
            line = W.QHBoxLayout()
            line.setSpacing(10)
            line.addWidget(glyph(icon, BLUE))
            caption = label(name, 'key')
            if field is self.resultPathLabel:
                self.resultCaption = caption
            line.addWidget(caption)
            line.addWidget(field, 1)
            intro.addLayout(line)
        intro.addStretch()
        options = W.QHBoxLayout()
        options.setSpacing(10)
        self.thresholdLabel = label('OK 范围', 'key')
        self.thresholdValue = label('—', 'value')
        self.ruleLink = button('', icon_name='open')
        self.ruleLink.setStyleSheet('''
            QPushButton { background: transparent; color: #1555a3; border: none;
                          padding: 0; min-height: 22px; font-weight: 600; }
            QPushButton:hover, QPushButton:focus { color: #007a83; text-decoration: underline; }
        ''')
        self.ruleLink.hide()
        self.collectValue = label('—', 'value')
        options.addWidget(self.thresholdLabel)
        options.addWidget(self.thresholdValue)
        options.addWidget(self.ruleLink)
        options.addSpacing(14)
        options.addWidget(label('图片收集', 'key'))
        options.addWidget(self.collectValue)
        options.addStretch()
        intro.addLayout(options)
        intro.addStretch()
        actions = W.QHBoxLayout()
        self.btnStartCheck = button('启动复判', 'start')
        self.btnStopCheck = button('停止复判', 'stop')
        self.btnStopCheck.setEnabled(False)
        actions.setSpacing(12)
        actions.addWidget(self.btnStartCheck, 1)
        actions.addWidget(self.btnStopCheck, 1)
        intro.addLayout(actions)
        hero.addLayout(intro, 39)
        viewer, preview = panel(False, 'viewer', 0)
        preview.setContentsMargins(0, 10, 0, 8)
        preview.setSpacing(6)
        self.imageView = Preview()
        preview.addWidget(self.imageView, 1)
        caption = W.QHBoxLayout()
        caption.setContentsMargins(16, 0, 14, 0)
        caption.setSpacing(8)
        caption.addWidget(glyph('camera', '#84dbff'))
        caption.addWidget(label('器件预览', 'sub'))
        self.frameTime = label('', 'caption')
        self.frameTime.setToolTip('最近显示的复判图片时间')
        caption.addWidget(self.frameTime)
        self.frameResult = FrameResult()
        self.imageStatus = PathLabel('复制图片名')
        self.imageStatus.setObjectName('caption')
        self.imageStatus.set_path('等待输入')
        self.imageStatus.copy_action.setEnabled(False)
        self.imageStatus.setMinimumHeight(self.frameResult.height())
        self.imageStatus.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.imageStatus.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        caption.addWidget(self.imageStatus, 2)
        caption.addWidget(self.frameResult)
        preview.addLayout(caption)
        hero.addWidget(viewer, 61)
        body.addLayout(hero, 6)
        row = W.QHBoxLayout()
        row.setSpacing(9)
        row.addWidget(glyph('chart', BLUE, 20))
        row.addWidget(label('AI 过滤率', 'section'))
        row.addWidget(label('历史累计', 'key'))
        row.addStretch()
        self.updated = label('等待统计')
        row.addWidget(self.updated)
        body.addLayout(row)
        self.metrics = Metrics()
        body.addLayout(self.metrics)
        journal, logs = panel(False, 'journal', 0)
        logs.setContentsMargins(16, 11, 14, 10)
        logs.setSpacing(6)
        toolbar = W.QHBoxLayout()
        toolbar.setSpacing(9)
        toolbar.addWidget(glyph('log', BLUE, 20))
        toolbar.addWidget(label('运行日志', 'section'))
        toolbar.addStretch()
        self.followLog = button('暂停滚动', 'compact', 'pause')
        self.openLog = button('打开日志', 'compact', 'open')
        self.logTextBox = EventLog()
        self.logFilter = LogFilter(self.logTextBox)
        self.logLevelLabel = label("日志等级")
        toolbar.addWidget(self.logLevelLabel)
        toolbar.addWidget(self.logFilter)
        toolbar.addWidget(self.followLog)
        toolbar.addWidget(self.openLog)
        logs.addLayout(toolbar)
        self.logTextBox.setReadOnly(True)
        self.logTextBox.setMaximumBlockCount(300)
        logs.addWidget(self.logTextBox, 1)
        body.addWidget(journal, 5)
        self.retranslateUi(mainWindow)

    def show_configuration(self):
        self.imagePathLabel.set_path(self.imagePath)
        self.resultCaption.setText("XML 路径" if self.device == "奔创SMT" else "结果路径")
        self.resultPathLabel.set_path(self.resPath)
        self.show_review_options(self.device)

    def show_review_options(self, device):
        book = RULE_BOOKS.get(device)
        self.thresholdLabel.setText('复判规则' if book else 'OK 范围')
        self.thresholdValue.setVisible(not book)
        self.thresholdValue.setText('' if book else str(self.okRange))
        self.ruleLink.setVisible(bool(book))
        self.ruleLink.setText(book or '')
        self.ruleLink.setToolTip('打开本地规则表，保存后下一板生效' if book else '')
        self.sampleShortcut.setVisible(bool(book))
        self.logLevelLabel.setVisible(bool(book))
        self.logFilter.set_review_mode(bool(book))
        self.collectValue.setText({'1': '全量' if book else '开启', '2': '智能筛选'}.get(str(self.collect), '关闭'))

    def set_motion(self, enabled):
        self.runLabel.set_motion(enabled)
        self.metrics.set_motion(enabled)
        self.imageView.set_motion(enabled)

    def show_frame(self, pixmap, result, filename, stamp=''):
        self.frameTime.setText(stamp)
        self.imageView.setPixmap(pixmap, result_key(result))
        self.frameResult.set_result(result)
        self.imageStatus.copy_action.setEnabled(not pixmap.isNull())
        self.imageStatus.set_path(filename)

    def retranslateUi(self, mainWindow):
        _translate = QtCore.QCoreApplication.translate
        title = "AOI智能复判系统V3"
        if getattr(sys, 'frozen', False):
            name = Path(sys.executable).stem
            if re.fullmatch(r"AOI智能复判系统V3\.\d+\.\d+", name):
                title = name
        mainWindow.setWindowTitle(_translate("mainWindow", title))
