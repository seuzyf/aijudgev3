"""仅主窗口使用的标题栏和缩放手柄，保留 Qt 的窗口状态和托盘行为。"""
from PyQt5 import QtCore, QtGui, QtWidgets as W
from PyQt5.QtCore import Qt, QEvent, QPoint, QRectF
from PyQt5.QtGui import QColor, QPainter, QPen


class WindowButton(W.QAbstractButton):
    def __init__(self, kind, text, callback):
        super().__init__()
        self.kind = kind
        self.set_label(text)
        self.setFixedSize(44, 38)
        self.setFocusPolicy(Qt.TabFocus)
        self.clicked.connect(callback)

    def set_label(self, text):
        self.setToolTip(text)
        self.setAccessibleName(text)

    def enterEvent(self, event):
        self.update()

    def leaveEvent(self, event):
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        ink = QColor('#263c54')
        if self.underMouse() or self.hasFocus() or self.isDown():
            close = self.kind == 'close'
            bg = '#c72e42' if close else '#e5edf6'
            if self.isDown():
                bg = '#9d1832' if close else '#c8dcef'
            if close:
                ink = QColor('white')
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(bg))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(2,1,-2,-1), 6, 6)
        p.translate(self.width()/2, self.height()/2)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(ink, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if self.kind == 'min':
            p.drawLine(-6, 3, 6, 3)
        elif self.kind == 'close':
            p.drawLine(-5,-5,5,5)
            p.drawLine(-5,5,5,-5)
        elif self.window().isMaximized():
            p.drawRect(QRectF(-6,-3,9,9))
            p.drawLine(-3,-3,-3,-6)
            p.drawLine(-3,-6,6,-6)
            p.drawLine(6,-6,6,3)
            p.drawLine(6,3,3,3)
        else:
            p.drawRect(QRectF(-5.5,-5.5,11,11))


class ResizeGrip(W.QWidget):
    """优先委托系统调整大小，平台不支持时用鼠标位移计算窗口边界。"""
    def __init__(self, window, edges, cursor):
        super().__init__(window)
        self.edges = edges
        self.setCursor(cursor)
        self.anchor = None

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        window = self.window()
        resize = getattr(window.windowHandle(), 'startSystemResize', None)
        self.anchor = None
        if not resize or not resize(self.edges):
            self.anchor = event.globalPos()
            self.initial = window.geometry()

    def mouseMoveEvent(self, event):
        if self.anchor is None or not event.buttons() & Qt.LeftButton:
            return
        window = self.window()
        rect = QtCore.QRect(self.initial)
        delta = event.globalPos() - self.anchor
        if self.edges & Qt.LeftEdge:
            rect.setLeft(min(rect.left()+delta.x(), rect.right()-window.minimumWidth()+1))
        if self.edges & Qt.RightEdge:
            rect.setWidth(max(window.minimumWidth(), rect.width()+delta.x()))
        if self.edges & Qt.TopEdge:
            rect.setTop(min(rect.top()+delta.y(), rect.bottom()-window.minimumHeight()+1))
        if self.edges & Qt.BottomEdge:
            rect.setHeight(max(window.minimumHeight(), rect.height()+delta.y()))
        window.setGeometry(rect)

    def mouseReleaseEvent(self, event):
        self.anchor = None


class TitleBar(W.QFrame):
    def __init__(self, window):
        super().__init__(window)
        self.setObjectName('head')
        self.host = window
        self.drag = None
        self.bar = W.QHBoxLayout(self)
        self.bar.setContentsMargins(22, 9, 9, 9)
        self.bar.setSpacing(11)
        self.max_button = WindowButton('max', '最大化', self.toggle_max)

    def add_controls(self):
        divider = W.QFrame()
        divider.setFixedSize(1, 22)
        divider.setStyleSheet('background:#d8e0e8')
        self.bar.addWidget(divider)
        controls = W.QHBoxLayout()
        controls.setSpacing(0)
        controls.addWidget(WindowButton('min', '最小化', self.host.showMinimized))
        controls.addWidget(self.max_button)
        controls.addWidget(WindowButton('close', '关闭到系统托盘，复判继续运行', self.host.close))
        self.bar.addLayout(controls)
        for item in self.findChildren(W.QLabel):
            item.setAttribute(Qt.WA_TransparentForMouseEvents)
        left, right, top, bottom = Qt.LeftEdge, Qt.RightEdge, Qt.TopEdge, Qt.BottomEdge
        self.grips = [ResizeGrip(self.host, edges, cursor) for edges, cursor in (
            (left, Qt.SizeHorCursor), (right, Qt.SizeHorCursor),
            (top, Qt.SizeVerCursor), (bottom, Qt.SizeVerCursor),
            (top | left, Qt.SizeFDiagCursor), (top | right, Qt.SizeBDiagCursor),
            (bottom | left, Qt.SizeBDiagCursor), (bottom | right, Qt.SizeFDiagCursor))]
        self.host.installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj is self.host and event.type() in (QEvent.Show, QEvent.Resize, QEvent.WindowStateChange):
            maximized = obj.isMaximized()
            if event.type() != QEvent.Resize:
                self.max_button.set_label('还原' if maximized else '最大化')
                self.max_button.update()
            w, h, e, c = obj.width(), obj.height(), 5, 9
            bounds = ((0,c,e,h-2*c), (w-e,c,e,h-2*c),
                      (c,0,w-2*c,e), (c,h-e,w-2*c,e),
                      (0,0,c,c), (w-c,0,c,c), (0,h-c,c,c), (w-c,h-c,c,c))
            for grip, box in zip(self.grips, bounds):
                grip.setVisible(not maximized and not obj.isFullScreen())
                grip.setGeometry(*box)
                if event.type() != QEvent.Resize:
                    grip.raise_()
        return super().eventFilter(obj, event)

    def toggle_max(self):
        self.drag = None
        if self.host.isMaximized():
            self.host.showNormal()
        else:
            self.host.showMaximized()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.toggle_max()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = event.pos()
            self.moving = False

    def mouseMoveEvent(self, event):
        if self.drag is None or not event.buttons() & Qt.LeftButton:
            return
        if not self.moving:
            if (event.pos()-self.drag).manhattanLength() < W.QApplication.startDragDistance():
                return
            self.moving = True
            if self.host.isMaximized():
                fraction = self.drag.x() / max(1, self.width())
                self.host.showNormal()
                self.drag = QPoint(round(fraction*self.host.width()), self.drag.y())
            self.host.move(event.globalPos() - self.drag)
            move = getattr(self.host.windowHandle(), 'startSystemMove', None)
            if move and move():
                self.drag = None
        else:
            self.host.move(event.globalPos() - self.drag)

    def mouseReleaseEvent(self, event):
        self.drag = None
