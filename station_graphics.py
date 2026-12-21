"""工作站的矢量控件与预览。动效只修改绘图参数，不驱动布局或业务状态。"""
import math
from PyQt5 import QtCore, QtGui, QtWidgets as W
from PyQt5.QtCore import Qt, QPointF, QRectF, QEasingCurve, QVariantAnimation
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF


def symbol(name, color='#345675', size=18):
    """24 单位网格上的线形图标，不依赖系统字符集。"""
    pix = QtGui.QPixmap(size*2, size*2)
    pix.fill(Qt.transparent)
    pix.setDevicePixelRatio(2)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size/24, size/24)
    p.setPen(QPen(QColor(color), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))

    def line(*points):
        p.drawPolyline(QPolygonF([QPointF(*pt) for pt in points]))

    if name == 'records':
        p.drawArc(QRectF(3,3,18,18), 166*16, -310*16)
        line((2,5),(3,10),(8,9))
        line((12,7),(12,12),(16,14))
    elif name == 'settings':
        for y, x in ((5,8), (12,16), (19,10)):
            p.drawLine(3,y,x-2,y)
            p.drawLine(x+2,y,21,y)
            p.drawEllipse(QPointF(x,y), 2.2, 2.2)
    elif name in ('in','out'):
        if name == 'out':
            p.translate(24,24)
            p.rotate(180)
        line((10,4),(20,4),(20,20),(10,20))
        line((2,12),(15,12))
        line((10,7),(15,12),(10,17))
    elif name == 'log':
        p.drawRoundedRect(QRectF(2,4,20,16), 2.5, 2.5)
        line((6,9),(9,12),(6,15))
        line((12,15),(17,15))
    elif name == 'chart':
        for x, y in ((4,14),(11,5),(18,9)):
            p.drawRoundedRect(QRectF(x-1,y,3,20-y), 1,1)
    elif name == 'camera':
        line((3,9),(3,4),(8,4))
        line((16,4),(21,4),(21,9))
        line((3,15),(3,20),(8,20))
        line((16,20),(21,20),(21,15))
        p.drawEllipse(QPointF(12,12), 4.,4.)
    elif name == 'open':
        line((12,4),(4,4),(4,20),(20,20),(20,13))
        line((14,3),(21,3),(21,10))
        line((11,13),(21,3))
    elif name == 'pause':
        p.drawLine(8,5,8,19)
        p.drawLine(16,5,16,19)
    elif name == 'play':
        line((6,4),(19,12),(6,20),(6,4))
    p.end()
    return pix


def animate(widget, duration, curve, change):
    motion = QVariantAnimation(widget)
    motion.setDuration(duration)
    motion.setEasingCurve(curve)
    motion.setStartValue(0.)
    motion.setEndValue(1.)
    motion.valueChanged.connect(change)
    return motion


class Gauge(W.QWidget):
    """数字立即显示真实值。外圈刻度和弧线仅辅助感知比例。"""
    def __init__(self, color, index):
        super().__init__()
        self.setFixedSize(70, 70)
        self.color = QColor(color)
        self.ratio = self.target = 0.
        self.enabled_motion = True
        self.motion = animate(self, 720 + index*110, QEasingCurve.OutQuint, self.move_to)
        self.setAccessibleName('过滤率')
        self.dial = QtGui.QPixmap(152, 152)
        self.dial.setDevicePixelRatio(2)
        self.dial.fill(Qt.transparent)
        p = QPainter(self.dial)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(38,38)
        for i in range(60):
            p.setPen(QPen(QColor('#94aec8' if i%5 == 0 else '#4b657f'), 1))
            p.drawLine(0,-36,0,-32 if i%5 == 0 else -34)
            p.rotate(6)
        p.setPen(QPen(QColor('#2e4761'), 5))
        p.drawEllipse(QPointF(), 26, 26)
        p.end()

    def move_to(self, value):
        self.ratio = value
        self.update()

    def set_motion(self, enabled):
        self.enabled_motion = enabled
        if not enabled:
            self.motion.stop()
            self.move_to(self.target)

    def animate(self, end):
        if self.target == end:
            return
        self.target = end
        self.motion.stop()
        if self.enabled_motion and abs(self.ratio-end) > .002:
            self.motion.setStartValue(self.ratio)
            self.motion.setEndValue(float(end))
            self.motion.start()
        else:
            self.move_to(end)

    def paintEvent(self, event):
        p = QPainter(self)
        p.scale(self.width()/76, self.height()/76)
        p.drawPixmap(0,0,self.dial)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(38,38)
        p.setPen(QPen(self.color, 5, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(QRectF(-26,-26,52,52), 90*16, -round(5760*self.ratio))
        if self.ratio:
            p.save()
            p.rotate(self.ratio*360)
            glow = QColor(self.color)
            glow.setAlpha(60)
            p.setPen(Qt.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QPointF(0,-26), 6.,6.)
            p.setBrush(Qt.white)
            p.drawEllipse(QPointF(0,-26), 2.,2.)
            p.restore()
        p.rotate(45)
        p.setPen(Qt.NoPen)
        for j in range(3):
            for i in range(3):
                p.setBrush(self.color if self.ratio*9 > (2-j)*3+i+.5 else QColor('#3a526b'))
                p.drawRect(QRectF(i*7-9.5,j*7-9.5,5,5))


class Preview(W.QWidget):
    """只在等待图片时扫描线稿。两幅静态图层共用一条移动的裁剪边界。"""
    PERIOD_MS = 7200

    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 176)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.picture = QtGui.QPixmap()
        self.running = False
        self.motion_enabled = True
        self.scan = QtCore.QTimer(self)
        self.scan.setInterval(33)
        self.clock = QtCore.QElapsedTimer()
        self.scan.timeout.connect(self.tick)
        self.phase = 0.
        self.drawing = self.lit = None
        self.result = ''
        self.focus = 1.
        self.lock_on = animate(self, 280, QEasingCurve.OutCubic, self.move_focus)

    def move_focus(self, value):
        self.focus = value
        self.update()

    def tick(self):
        self.set_scan_time(self.clock.elapsed())

    def set_scan_time(self, elapsed_ms):
        # 平滑往返。在芯片中央接近匀速，端部减速到零，无跳帧回卷。
        angle = math.tau * (elapsed_ms % self.PERIOD_MS) / self.PERIOD_MS
        old = self.scan_x()
        self.phase = .5 - .482*math.cos(angle) - .018*math.cos(3*angle)
        new = self.scan_x()
        self.update(math.floor(min(old,new))-10, 0, math.ceil(abs(new-old))+22, self.height())

    def scan_x(self):
        reach = min(self.width()/2-32, 245*self.height()/252)
        return self.width()/2 + reach*(2*self.phase-1)

    def set_running(self, running):
        self.running = running
        self.adjust_motion()
        self.update()

    def set_motion(self, enabled):
        self.motion_enabled = enabled
        self.adjust_motion()
        self.update()

    def adjust_motion(self):
        active = self.motion_enabled and self.isVisible() and not self.window().isMinimized()
        if active and self.running and self.picture.isNull():
            if not self.scan.isActive():
                self.clock.start()
                self.phase = 0.
                self.scan.start()
                self.update()
        else:
            self.scan.stop()
        if not active or self.picture.isNull():
            self.lock_on.stop()
            self.focus = 1.

    def showEvent(self, event):
        self.adjust_motion()

    def hideEvent(self, event):
        self.scan.stop()
        self.lock_on.stop()
        self.focus = 1.

    def setPixmap(self, picture, result=''):
        changed = self.picture.isNull() or self.result != result
        self.picture = picture
        self.result = result
        self.adjust_motion()
        if (changed and not picture.isNull() and self.motion_enabled
                and self.isVisible() and not self.window().isMinimized()):
            self.lock_on.stop()
            self.focus = 0.
            self.lock_on.start()
        self.update()

    def schematic(self, bright):
        layer = QtGui.QPixmap(self.size())
        layer.fill(QColor('#091a30'))
        p = QPainter(layer)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(self.rect().center())
        scale = min(self.height()/252, self.width()/495)
        p.scale(scale, scale)
        # 反白工程线稿。扫描前后只切换铜箔、焊盘与轮廓的色阶，底格不闪动。
        def point(x, y, z=0):
            return QPointF((x-y)*1.3, (x+y)*.595-z+6)

        def path(points):
            p.drawPolyline(QPolygonF([point(*v) for v in points]))

        def slab(x, y, w, h, z, depth, face):
            corners = [(x,y), (x+w,y), (x+w,y+h), (x,y+h)]
            top = [point(a,b,z) for a,b in corners]
            bottom = [point(a,b,z-depth) for a,b in corners]
            for a, b in [(1,2), (2,3)]:
                p.setBrush(QColor('#0d4665' if a == 1 else '#102943'))
                p.drawPolygon(QPolygonF([top[a],top[b],bottom[b],bottom[a]]))
            p.setBrush(QColor(face))
            p.drawPolygon(QPolygonF(top))

        p.setPen(QPen(QColor('#213b52'), .6))
        for i in range(-640, 641, 16):
            path([(i,-640), (i,640)])
            path([(-640,i), (640,i)])
        p.setPen(QPen(QColor('#446680'), 1.45))
        for x in range(-320,321,32):
            for y in range(-320,321,32):
                p.drawPoint(point(x,y))
        edge = '#8ef2e6' if bright else '#86bce0'
        copper = '#47cabc' if bright else '#538eaf'
        p.setPen(QPen(QColor(copper), .9))
        slab(-90,-69,180,138,-6,4,'#0b213a')
        p.setPen(QPen(QColor(edge), 1.25))
        slab(-90,-69,180,138,0,5,'#0b3545' if bright else '#102b46')
        p.setPen(QPen(QColor(copper), 1))
        p.setBrush(Qt.NoBrush)
        for i in range(7):
            for sign in (-1, 1):
                corner = 45+i*3
                x = 77-i
                path([(sign*37, i*7-21), (sign*corner, i*7-21), (sign*x,i*8-19)])
                p.drawEllipse(point(sign*x,i*8-19), 1.8, 1.8)
                path([(i*7-21,sign*37), (i*7-21,sign*44), (i*10-20,sign*60)])
                p.drawEllipse(point(i*10-20,sign*60), 2., 2.)
        p.setPen(QPen(QColor(edge), 1.1))
        for x in (-79,79):
            for y in (-58,58):
                p.drawEllipse(point(x,y), 4., 4.)
        for x, y in [(-70,-40), (-57,-40), (59,40), (72,40), (-65,34), (57,-42)]:
            slab(x-4,y-7,8,14,6,6,'#226082')
            path([(x-4,y-3,6),(x+4,y-3,6)])
            path([(x-4,y+3,6),(x+4,y+3,6)])
        p.setPen(QPen(QColor(copper), .75))
        for i in range(-25,26,5):
            for side in (-1,1):
                slab(i-1.4,side*34-5,2.8,10,4,4,edge)
                slab(side*34-5,i-1.4,10,2.8,4,4,edge)
        p.setPen(QPen(QColor(edge), 1.1))
        slab(-31,-31,62,62,16,14,'#12425a')
        slab(-27,-27,54,54,19,3,'#091b34')
        p.setBrush(QColor('#d7ffff'))
        p.drawEllipse(point(-21,-21,19), 2.,2.)
        p.setPen(Qt.NoPen)
        for i in range(-4,5):
            for j in range(-4,5):
                core = max(abs(i), abs(j)) <= 1
                p.setBrush(QColor(edge if core else copper))
                x, y = 4*i, 4*j
                d = 1.55 if core else .85
                p.drawPolygon(QPolygonF([point(x-d,y-d,19), point(x+d,y-d,19),
                                         point(x+d,y+d,19), point(x-d,y+d,19)]))
        p.resetTransform()
        p.setPen(QPen(QColor('#6087a9'), 1))
        for x in range(32, self.width()-24, 10):
            tick = 7 if (x-32) % 50 == 0 else 3
            p.drawLine(x, 0, x, tick)
            p.drawLine(x, self.height()-1, x, self.height()-1-tick)
        p.setPen(QPen(QColor('#85bdde'), 1))
        for x, y in [(16,16),(self.width()-16,16),(16,self.height()-16),(self.width()-16,self.height()-16)]:
            p.drawLine(x-5,y,x+5,y)
            p.drawLine(x,y-5,x,y+5)
        p.end()
        return layer

    def paintEvent(self, event):
        p = QPainter(self)
        if not self.picture.isNull():
            p.fillRect(self.rect(), QColor('#091a30'))
            size = self.picture.size().scaled(self.size() - QtCore.QSize(20,20), Qt.KeepAspectRatio)
            target = QtCore.QRect(QtCore.QPoint(), size)
            target.moveCenter(self.rect().center())
            # 实图即时原色显示。锁定动画只移动外部四角，保证焊点始终可见。
            if getattr(self, '_scale_key', None) != (self.picture.cacheKey(), size):
                self._scaled = self.picture.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self._scale_key = self.picture.cacheKey(), size
            p.drawPixmap(target.topLeft(), self._scaled)
            color = {'OK':'#42efb8', 'NG':'#ff647e'}.get(self.result, '#71bcff')
            p.setPen(QPen(QColor(color), 2))
            pad = round(5 + (1-self.focus)*3)
            length = round(17 + (1-self.focus)*12)
            border = target.adjusted(-pad,-pad,pad,pad)
            for x, dx in ((border.left(),1),(border.right(),-1)):
                for y, dy in ((border.top(),1),(border.bottom(),-1)):
                    p.drawLine(x, y, x+length*dx, y)
                    p.drawLine(x, y, x, y+length*dy)
            return
        if self.drawing is None or self.drawing.size() != self.size():
            self.drawing = self.schematic(False)
            self.lit = None
        p.drawPixmap(0,0,self.drawing)
        if self.running and self.motion_enabled:
            if self.lit is None:
                self.lit = self.schematic(True)
            x = self.scan_x()
            # 细游标与上下标尺相交。菱形固定在标尺上，不在实图上叠加特效。
            boundary = round(x)
            p.drawPixmap(0,0,self.lit,0,0,boundary,self.height())
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor('#a2fff2'), 1.25))
            p.drawLine(QPointF(x,5), QPointF(x,self.height()-5))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor('#80f2de'))
            for y in (5, self.height()-5):
                p.drawPolygon(QPolygonF([QPointF(x-4,y), QPointF(x,y-4),
                                         QPointF(x+4,y), QPointF(x,y+4)]))


class StationState(W.QWidget):
    """复判进程状态常驻显示。右侧是状态动效，不代表来板频率或推理速度。"""
    states = {
        # 主标题、标题简写、标记色、底色
        'running': ('复判运行中', 'LIVE', '#61edc7', '#0b383d'),
        'restart': ('复判已停止', 'STOP', '#ffca75', '#493223'),
        'idle': ('待机', 'READY', '#b6d7fa', '#23384d'),
        'checking': ('检查路径', 'CHECK', '#87dafa', '#163b56'),
        'error': ('复判异常', 'ERROR', '#ff9aa7', '#542333'),
    }

    def __init__(self):
        super().__init__()
        self.setFixedHeight(68)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.motion_enabled = True
        self.last_key = None
        self.clock = QtCore.QElapsedTimer()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.title = W.QLabel(self)
        self.title.setStyleSheet('color:white;font-size:18px;font-weight:700;')
        self.title.setTextFormat(Qt.PlainText)
        self.caption = W.QLabel(self)
        self.caption.setTextFormat(Qt.PlainText)
        self.caption.setStyleSheet('color:#f2f7ff;font-size:13px;')
        self.short = W.QLabel(self)
        font = self.short.font()
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.1)
        self.short.setFont(font)
        self.setToolTip('复判进程状态。动画仅指示运行状态，来板和判定信息见预览及日志。')
        self.show_state('idle')

    def show_state(self, key):
        if self.last_key == key:
            return
        self.last_key = key
        title, short, fg, self.paper = self.states[key]
        self.setAccessibleName(title)
        self.title.setText(title)
        self.title.adjustSize()
        self.color = QColor(fg)
        self.short.setStyleSheet(f'color:{fg};font-size:11px;font-weight:700;')
        self.short.setText(short)
        self.short.adjustSize()
        self.title.move(66, 8)
        self.short.move(self.title.geometry().right()+10, 14)
        self.clock.start()
        self.seconds = 0.
        self.adjust_motion()
        self.update()

    def resizeEvent(self, event):
        self.caption.setGeometry(66, 35, self.width()-76, 24)

    def set_motion(self, enabled):
        self.motion_enabled = enabled
        self.adjust_motion()
        self.update()

    def tick(self):
        self.seconds = self.clock.elapsed() / 1000.
        self.update(4, 4, 59, 60)
        self.update(self.width() - self.trace_width() - 17, 6, self.trace_width()+10, 56)

    def adjust_motion(self):
        if (self.motion_enabled and self.last_key in ('running','checking','restart')
                and self.isVisible() and not self.window().isMinimized()):
            self.timer.start(33 if self.last_key != 'restart' else 80)
        else:
            self.timer.stop()
            self.seconds = 0.

    def hideEvent(self, event):
        self.timer.stop()

    def showEvent(self, event):
        self.adjust_motion()

    def trace_width(self):
        return max(0, min(170, self.width()-253))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.paper))
        p.drawRoundedRect(QRectF(self.rect()), 8,8)
        if event.region().intersects(QtCore.QRect(4, 4, 59, 60)):
            p.save()
            p.translate(34,34)
            self.draw_indicator(p)
            p.restore()
        # 为标题和说明预留真实文字宽度，倒计时与路径错误提示优先。
        left = max(self.width()-self.trace_width()-14, self.short.geometry().right()+12,
                   78+self.caption.fontMetrics().horizontalAdvance(self.caption.text()))
        width = self.width()-14-left
        if width >= 40 and event.rect().right() >= left:
            p.translate(left, 34)
            self.draw_trace(p, width)

    def draw_indicator(self, p):
        key = self.last_key
        c = QColor(self.color)
        c.setAlpha(64)
        p.setPen(QPen(c, 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(), 22, 22)
        if key in ('running', 'checking'):
            # 定位标志保持不动，仅外圈短弧平滑旋转。
            phase = math.tau*self.seconds/3.6
            angle = 90 - math.degrees(phase + .13*math.sin(phase))
            p.setPen(QPen(self.color, 2, Qt.SolidLine, Qt.RoundCap))
            for offset in (0,180):
                p.drawArc(QRectF(-22,-22,44,44), round(16*(angle+offset)), 66*16)
        c.setAlpha(33)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawEllipse(QPointF(), 16,16)
        p.setBrush(self.color)
        if key == 'running':
            p.drawPolygon(QPolygonF([QPointF(-5,-8), QPointF(9,0), QPointF(-5,8)]))
        elif key == 'error':
            p.drawRoundedRect(QRectF(-2,-10,4,13),2,2)
            p.drawEllipse(QPointF(0,8),2.3,2.3)
        elif key == 'checking':
            for x in (-7,0,7):
                p.drawEllipse(QPointF(x,0), 2.,2.)
        elif key == 'idle':
            for x in (-6, 2):
                p.drawRoundedRect(QRectF(x,-7,4,14), 1,1)
        else:
            p.drawRoundedRect(QRectF(-7,-7,14,14), 2,2)

    def draw_trace(self, p, width):
        key = self.last_key
        c = QColor(self.color)
        p.setBrush(Qt.NoBrush)
        c.setAlpha(34)
        p.setPen(QPen(c, .8))
        for y in (-20,0,20):
            p.drawLine(0,y,width,y)
        for x in range(0,width+1,14):
            p.drawLine(x,-20,x,20)
        if key == 'running':
            # 两端固定，只有相位在移动。细线和菱形标记共用波形坐标。
            phase = math.tau*self.seconds/3.6
            offset = phase + .16*math.sin(phase)
            amplitude = 14 + 1.5*math.sin(phase)

            def wave(u):
                return amplitude * math.sin(math.pi*u)**2 * math.sin(4*math.pi*u-offset)

            count = max(32, width//2)
            points = QPolygonF([QPointF(width*i/count, wave(i/count)) for i in range(count+1)])
            for ink in ('#79b9de', '#68efc9'):
                p.setPen(QPen(QColor(ink), 1.45))
                p.drawPolyline(points)
                p.scale(1,-1)
            p.setPen(Qt.NoPen)
            p.setBrush(self.color)
            for u in (.32, .68):
                x, y = width*u, -wave(u)
                p.drawPolygon(QPolygonF([QPointF(x-3,y), QPointF(x,y-3),
                                         QPointF(x+3,y), QPointF(x,y+3)]))
        else:
            # 停止只保留微弱的呼吸刻度，待机与故障保持静止。
            phase = .5 - .5*math.cos(math.tau*self.seconds/3.6)
            for i in range(0, width+1, 7):
                u = i/width
                if key == 'checking':
                    value = max(0., 1-abs(u-phase)*4)
                elif key == 'restart':
                    value = .25*phase
                else:
                    value = 0.
                c.setAlpha(round(105+145*value))
                p.setPen(QPen(c,1.5))
                h = 2 + 11*value
                p.drawLine(QPointF(i,-h), QPointF(i,h))
