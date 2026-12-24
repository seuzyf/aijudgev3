import logging
logger = logging.getLogger("aoi." + __name__)
import multiprocessing
import station_sync
import os
import re
import sys
import threading
import tempfile
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QAction, QApplication, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLineEdit, QMainWindow, QMenu, QMessageBox, QSystemTrayIcon,
    QVBoxLayout
)

from history_stats import History
from history_view import DataQueryDialog, Load
from mainForm import RULE_BOOKS, Ui_mainWindow, STYLE, button, label, panel, DropDown
from review_log import BACKUPS, ReviewProcess, configure
from review_preview import PREVIEW_PERIOD_MS
from station_graphics import symbol
from utils import DEVICE_MODULE_MAP, read_config_text


# 用于 Windows 开机自启
try:
    import winreg
except ImportError:
    winreg = None

# ============== 开机自启相关工具函数 ==============
APP_NAME = "AOI_Judge_System_V3"
SCRIPT_PATH = Path(__file__).resolve()
APP_DIR = Path(sys.executable if getattr(sys, 'frozen', False) else SCRIPT_PATH).resolve().parent


def _get_startup_command():
    """构建开机自启的启动命令"""
    if getattr(sys, 'frozen', False):
        # 打包后的 exe
        return f'"{sys.executable}"'
    else:
        # 开发环境，优先使用 pythonw.exe 避免弹出控制台
        python_dir = os.path.dirname(sys.executable)
        pythonw = os.path.join(python_dir, 'pythonw.exe')
        if not os.path.exists(pythonw):
            pythonw = sys.executable
        script_path = SCRIPT_PATH
        return f'"{pythonw}" "{script_path}"'


def set_auto_start(enable):
    """设置或取消开机自启（写注册表 HKCU\\...\\Run）"""
    if winreg is None:
        logging.error("当前系统不支持 winreg 模块，无法设置开机自启")
        return False
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_SET_VALUE
        )
        try:
            if enable:
                cmd = _get_startup_command()
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, cmd)
                logger.debug(f"已开启开机自启: {cmd}")
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                    logger.debug("已关闭开机自启")
                except FileNotFoundError:
                    pass
        finally:
            winreg.CloseKey(key)
        return True
    except Exception as e:
        logging.error(f"设置开机自启失败: {e}")
        return False


def is_auto_start_enabled():
    """检查当前是否已启用开机自启"""
    if winreg is None:
        return False
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_READ
        )
        try:
            winreg.QueryValueEx(key, APP_NAME)
            return True
        except FileNotFoundError:
            return False
        finally:
            winreg.CloseKey(key)
    except Exception as e:
        logging.error(f"检查开机自启状态失败: {e}")
        return False



def open_rule_book(parent, device):
    book = RULE_BOOKS.get(device)
    if not book:
        return
    path = APP_DIR / book
    if not path.is_file():
        QMessageBox.warning(parent, '未找到规则表', f'请将 {book} 放到程序目录。\n{path}')
    elif not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
        QMessageBox.warning(parent, '无法打开规则表', f'请检查 Excel 或 WPS 的文件关联。\n{path}')


class SettingsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('系统设置')
        self.setStyleSheet(STYLE)
        self.resize(688, 475)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(16)
        heading = QHBoxLayout()
        heading.addWidget(label('系统参数设置', 'title'))
        heading.addStretch()
        self.motion_toggle = QtWidgets.QCheckBox('界面动效')
        self.motion_toggle.setChecked(parent.imageView.motion_enabled)
        self.motion_toggle.setToolTip('控制状态波形、等待扫描、判定边框和统计环动画')
        heading.addWidget(self.motion_toggle)
        layout.addLayout(heading)
        card, body = panel()
        self.pages = QtWidgets.QTabWidget()
        self.pages.setStyleSheet("""
            QTabWidget::pane {border:none;}
            QTabBar::tab {background:#e3eaf2;color:#415b75;padding:9px 25px;margin-right:4px;border-radius:5px;}
            QTabBar::tab:selected {background:#195ab4;color:white;font-weight:bold;}
        """)
        layout.addWidget(self.pages)
        self.pages.addTab(card, '复判参数')
        self.setup_transfer(parent.transfer)
        form = QFormLayout()
        body.addLayout(form)
        form.setSpacing(14)
        self.device_combo = DropDown()
        self.device_combo.addItems(list(DEVICE_MODULE_MAP))
        self.device_combo.setCurrentText(parent.device)
        form.addRow('设备类型', self.device_combo)
        self.paths = []
        for title, value in [('图片路径', parent.imagePath), ('结果路径', parent.resPath)]:
            row = QHBoxLayout()
            edit = QLineEdit(value)
            edit.setPlaceholderText('输入路径或选择文件夹')
            self.paths.append(edit)
            row.addWidget(edit)
            choose = button('浏览')
            choose.setAutoDefault(False)
            choose.clicked.connect(lambda _, target=edit: self.choose_folder(target))
            row.addWidget(choose)
            path_label = QtWidgets.QLabel(title)
            form.addRow(path_label, row)
        self.result_caption = path_label
        self.ok_range_combo = DropDown()
        self.ok_range_combo.setEditable(True)
        self.ok_range_combo.setInsertPolicy(QComboBox.NoInsert)
        self.ok_range_combo.setCompleter(None)
        self.ok_range_combo.lineEdit().setPlaceholderText('0 至 1，可手动输入')
        self.ok_range_combo.addItems([f'{i / 10:.1f}' for i in range(11)])
        value = str(parent.okRange)
        if re.fullmatch(r'[0-9]+(?:\.[0-9]*)?[eE][+-]?\d{1,3}', value):
            value = format(Decimal(value), 'f')
        if self.ok_range_combo.findText(value) < 0:
            self.ok_range_combo.addItem(value)
        self.ok_range_combo.setCurrentText(value)
        threshold = QHBoxLayout()
        threshold.addWidget(self.ok_range_combo, 1)
        self.rule_button = button('打开规则表', icon_name='open')
        self.rule_button.setAutoDefault(False)
        self.rule_button.clicked.connect(lambda: open_rule_book(self, self.device_combo.currentText()))
        threshold.addWidget(self.rule_button, 1)
        self.range_hint = label('')
        threshold.addWidget(self.range_hint)
        self.range_label = QtWidgets.QLabel()
        form.addRow(self.range_label, threshold)
        self.collect_combo = DropDown()
        self.collect_combo.addItems(['关闭', '开启'])
        self.device_combo.currentTextChanged.connect(self.update_collection)
        self.update_collection(self.device_combo.currentText())
        self.collect_combo.setCurrentIndex(min(int(parent.collect), self.collect_combo.count() - 1))
        form.addRow('图片收集', self.collect_combo)
        self.auto_start_combo = DropDown()
        self.auto_start_combo.addItems(['关闭', '开启'])
        self.auto_start_combo.setCurrentIndex(int(parent.autoStart))
        form.addRow('开机自启', self.auto_start_combo)
        actions = QHBoxLayout()
        actions.addWidget(label('回传设置保存后生效。复判路径下次启动时生效。'), 1)
        for title, role, slot in [('取消', '', self.reject), ('保存设置', 'primary', self.accept)]:
            control = button(title, role)
            control.setAutoDefault(False)
            control.clicked.connect(slot)
            if role == 'primary':
                self.save_button = control
                control.setDefault(True)
            actions.addWidget(control)
        layout.addLayout(actions)
        self.ok_range_combo.editTextChanged.connect(self.validate_range)
        self.device_combo.currentTextChanged.connect(self.validate_range)
        self.validate_range()

    def setup_transfer(self, service):
        self.service = service
        cfg = service.cfg
        card, body = panel()
        self.pages.addTab(card, '数据回传')
        self.sync_enabled = QtWidgets.QCheckBox('自动回传至产线服务器')
        self.sync_enabled.setChecked(cfg['enabled'])
        body.addWidget(self.sync_enabled)
        form = QFormLayout()
        form.setSpacing(12)
        body.addLayout(form)
        row = QHBoxLayout()
        self.sync_path = QLineEdit(cfg['path'])
        self.sync_path.setPlaceholderText(r'例如 \\server\AOI共享\复判数据')
        row.addWidget(self.sync_path)
        browse = button('浏览')
        browse.setAutoDefault(False)
        browse.clicked.connect(lambda: self.choose_folder(self.sync_path))
        row.addWidget(browse)
        form.addRow('回传路径', row)
        row = QHBoxLayout()
        row.addWidget(label('每'))
        self.every = QtWidgets.QSpinBox()
        self.every.setRange(1, 999)
        self.every.setValue(cfg['every'])
        self.unit = DropDown()
        self.unit.addItems(list(station_sync.UNITS))
        self.unit.setCurrentText(cfg['unit'])
        row.addWidget(self.every)
        row.addWidget(self.unit)
        row.addWidget(label('同步一次'))
        row.addStretch()
        form.addRow('同步频率', row)
        note = label('首次回传全部本机复判历史及当前工作台样本库（含导入原图、条码、人工标注和复测记录），后续只传增量。请使用授权共享目录。不会删除本机文件。')
        note.setWordWrap(True)
        body.addWidget(note)
        body.addStretch()
        row = QHBoxLayout()
        body.addLayout(row)
        self.sync_status = label('')
        self.sync_status.setWordWrap(True)
        row.addWidget(self.sync_status, 1)
        self.send_now = button('立即回传')
        self.send_now.setAutoDefault(False)
        self.send_now.clicked.connect(self.manual_sync)
        row.addWidget(self.send_now)
        self.poll = QTimer(self)
        self.poll.timeout.connect(self.update_transfer)
        self.poll.start(1000)
        self.update_transfer()

    def sync_config(self):
        return dict(self.service.cfg, enabled=self.sync_enabled.isChecked(),
                    path=self.sync_path.text().strip(), every=self.every.value(), unit=self.unit.currentText())

    def update_transfer(self):
        saved = self.sync_config() == self.service.cfg
        status = self.service.status if saved else '请先保存新的回传设置'
        self.sync_status.setText(status[:110])
        self.sync_status.setToolTip(status)
        self.send_now.setEnabled(saved and self.service.cfg['enabled'] and
                                 status not in ('等待回传', '正在回传…'))

    def manual_sync(self):
        if self.sync_config() == self.service.cfg and self.service.cfg['enabled']:
            self.service.wake.set()
            self.send_now.setEnabled(False)

    def update_collection(self, device):
        self.result_caption.setText("XML 路径" if device == "奔创SMT" else "结果路径")
        self.paths[1].setPlaceholderText("选择器件 XML 所在的 Image 或产品目录" if device == "奔创SMT" else "输入路径或选择文件夹")
        smart = device in RULE_BOOKS
        self.collect_combo.setItemText(1, '全量收集' if smart else '开启')
        if smart and self.collect_combo.count() == 2:
            self.collect_combo.addItem('全量收集 + 智能筛选')
        elif not smart and self.collect_combo.count() > 2:
            self.collect_combo.removeItem(2)
        self.collect_combo.setToolTip(
            '保留原有归档，另将原图和判定记录加入本机样本库。点击「AI 工作台」查看。'
            if smart else '')

    def validate_range(self):
        book = RULE_BOOKS.get(self.device_combo.currentText())
        self.range_label.setText('复判规则' if book else 'OK 范围')
        self.rule_button.setVisible(bool(book))
        self.ok_range_combo.setVisible(not book)
        if book:
            self.rule_button.setText(f'打开规则表  {book}')
            self.rule_button.setToolTip(str(APP_DIR / book))
            self.range_hint.setText('表格保存后下一板生效')
            self.range_hint.setStyleSheet('')
            self.save_button.setEnabled(True)
            return True
        text = self.ok_range_combo.currentText().strip()
        try:
            value = Decimal(text)
            valid = bool(re.fullmatch(r'[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', text)) and 0 <= value <= 1
        except (InvalidOperation, ValueError):
            valid = False
        self.save_button.setEnabled(valid)
        self.range_hint.setText('可选或输入 0 到 1，含两端' if valid else '请输入 0 到 1 之间的数字')
        self.range_hint.setStyleSheet('' if valid else 'font-weight:700;color:#ad2536;')
        return valid

    def accept(self):
        try:
            station_sync.validate(self.sync_config())
        except ValueError as exc:
            self.pages.setCurrentIndex(1)
            self.sync_path.setFocus()
            self.sync_status.setText(str(exc))
            QMessageBox.warning(self, '数据回传', str(exc))
            return
        if self.validate_range():
            super().accept()
        else:
            self.ok_range_combo.setFocus()

    def choose_folder(self, target):
        path = QFileDialog.getExistingDirectory(self, '选择文件夹', target.text())
        if path:
            target.setText(path)


class PyQtMainEntry(QMainWindow, Ui_mainWindow):
    paths_checked = QtCore.pyqtSignal(int, bool)

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.ruleLink.clicked.connect(lambda: open_rule_book(self, self.deviceTitle.text()))
        self.error_dialog_is_visible = False
        self.last_error_message = None
        self.imagePath, self.resPath = '', ''
        self.okRange = 0.5
        self.collect = 1
        self.device = "神州"
        self.autoStart = 0

        self.init_system_tray()

        self.screen_log = configure()
        self.followLog.clicked.connect(self.toggle_follow)
        self.openLog.clicked.connect(self.open_log)
        self.follow = True
        self.worker = None
        self.path_ticket = 0
        self.checking_start = False
        self.pending_paths = None
        self.paths_checked.connect(self._paths_ready, Qt.QueuedConnection)
        self.history = History()
        self.stats_busy = False
        self.last_signature = object()
        self.stats_error = ''
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_log)
        self.timer.start(200)
        self.transfer = station_sync.SyncService()
        self.destroyed.connect(self.transfer.stop)
        self.configFilePath = 'config.txt'
        if not os.path.exists(self.configFilePath):
            self.saveConfig()
        self.imagePath, self.resPath, self.okRange, self.collect, self.device, auto = self.readConfig(self.configFilePath)
        self.autoStart = int(auto == '1')
        self.show_device()
        self.actionSettings = QAction("系统参数设置", self)
        self.actionSettings.triggered.connect(self.open_settings_dialog)
        self.menuSystem.addAction(self.actionSettings)
        self.actionMotion = QAction('界面动效', self)
        self.actionMotion.setCheckable(True)
        self.motion_settings = QtCore.QSettings(str(Path('interface.ini').resolve()), QtCore.QSettings.IniFormat)
        self.actionMotion.setChecked(self.motion_settings.value('motion', True, type=bool))
        self.actionMotion.toggled.connect(self._motion_changed)
        self.menuSystem.addAction(self.actionMotion)
        self.set_motion(self.actionMotion.isChecked())
        self.actionDataQuery = QAction("复判记录查询", self)
        self.actionDataQuery.triggered.connect(self.open_data_query_dialog)
        self.queryShortcut.clicked.connect(self.actionDataQuery.trigger)
        self.sampleShortcut.clicked.connect(self.open_samples)
        self.actionClearLogs = QAction("清理系统日志", self)
        self.actionClearLogs.triggered.connect(self.clear_log_files)
        self.menuSystem.addAction(self.actionClearLogs)
        self.menuSystem.addSeparator()
        self.menuSystem.addAction('退出程序', self.quit_app)
        self.btnStartCheck.clicked.connect(self.btnStartCheckClk)
        self.btnStopCheck.clicked.connect(self.btnStopCheckClk)
        self.preview_ticks = 0
        self.imageTimer = QTimer(self)
        self.imageTimer.timeout.connect(self.update_display_image)
        self.imageTimer.setInterval(PREVIEW_PERIOD_MS)
        self.set_running(False)
        self.dataTimer = QTimer(self)
        self.dataTimer.timeout.connect(self.ShowResult)
        self.show_default_image()
        logger.debug("软件启动")
        # ---------- 自动重启定时器 ----------
        self.restart_timer = QTimer(self)
        self.restart_timer.setSingleShot(True)
        self.restart_timer.timeout.connect(self.auto_restart_check)
        # ---------- 倒计时显示定时器 ----------
        self.countdown_timer = QTimer(self)
        self.countdown_timer.timeout.connect(self.update_countdown)
        self.countdown_seconds = 0

        # ---------- 1分钟自动启动复判 ----------
        self.user_interacted = False  # 用户是否手动操作过（启动/停止）
        self.auto_start_timer = QTimer(self)
        self.auto_start_timer.setSingleShot(True)
        self.auto_start_timer.timeout.connect(self.auto_start_check)
        self.auto_start_countdown_timer = QTimer(self)
        self.auto_start_countdown_timer.timeout.connect(self.update_auto_start_countdown)
        self.auto_start_seconds = 60

        # 以注册表实际状态为准同步开机自启配置
        actual_auto = 1 if is_auto_start_enabled() else 0
        if actual_auto != self.autoStart:
            self.autoStart = actual_auto
            self.saveConfig()
        # 同步托盘菜单勾选状态
        self.update_tray_auto_start_action()

        self._check_paths(start=False)
        # 在 1366×768 等维修站分辨率上为任务栏和系统标题栏留出空间。
        screen = QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self.resize(min(self.width(), area.width()-24), min(self.height(), area.height()-48))

    def _motion_changed(self, enabled):
        self.motion_settings.setValue('motion', enabled)
        self.set_motion(enabled)

    def _check_paths(self, start):
        # 不在 Qt 主线程访问网络盘。相同路径正在检查时手动启动可复用该次检查。
        paths = self.imagePath, self.resPath
        self.checking_start = start
        if start:
            self.btnStartCheck.setEnabled(False)
            self.tray_start.setEnabled(False)
            self.btnStopCheck.setEnabled(True)
            self.tray_stop.setEnabled(True)
        self.runLabel.show_state('checking')
        self.state.setText('正在检查图片和 XML 路径…' if self.device == '奔创SMT' else '正在检查图片和结果路径…')
        if paths == self.pending_paths:
            return
        self.path_ticket += 1
        ticket = self.path_ticket
        self.pending_paths = paths
        if not all(paths):
            self._paths_ready(ticket, False)
            return

        def check():
            try:
                valid = all(os.path.isdir(path) for path in paths)
            except (ValueError, OSError):
                valid = False
            try:
                self.paths_checked.emit(ticket, valid)
            except RuntimeError:
                pass  # 应用已退出，网络盘调用才返回

        threading.Thread(target=check, name='check-paths', daemon=True).start()

    @QtCore.pyqtSlot(int, bool)
    def _paths_ready(self, ticket, valid):
        if ticket != self.path_ticket or self.worker:
            return
        start, self.checking_start = self.checking_start, False
        self.pending_paths = None
        self.set_running(False)
        if not valid:
            if start:
                self.runLabel.show_state('error')
                self.state.setText('路径不可用，请检查设置和共享连接')
                logging.error('路径不可用，图片路径=%s，结果路径=%s', self.imagePath, self.resPath)
            else:
                self.state.setText('请先配置可用的图片和 XML 路径' if self.device == '奔创SMT' else '请先配置可用的图片路径和结果路径')
            return
        if start:
            self._start_worker()
        elif not self.user_interacted:
            self.auto_start_seconds = 60
            self.state.setText('系统将在 60 秒后自动启动复判')
            self.auto_start_countdown_timer.start(1000)
            self.auto_start_timer.start(60000)
            logger.debug('配置已就绪，启动1分钟自动启动倒计时')

    def auto_start_check(self):
        """1分钟后自动启动复判"""
        if self.user_interacted:
            logger.debug("用户已手动操作，跳过自动启动")
            return
        logger.debug("1分钟自动启动复判")
        self.btnStartCheckClk()

    def update_auto_start_countdown(self):
        """更新自动启动倒计时显示"""
        self.auto_start_seconds -= 1
        if self.auto_start_seconds > 0:
            self.state.setText(f"系统将在 {self.auto_start_seconds} 秒后自动启动复判")
        else:
            self.auto_start_countdown_timer.stop()

    def auto_restart_check(self):
        """30秒后自动重新启动复判"""
        logger.debug("自动重新启动复判")
        self.btnStartCheckClk()

    def update_countdown(self):
        """每秒更新倒计时显示"""
        self.countdown_seconds -= 1
        if self.countdown_seconds > 0:
            self.state.setText(f"{self.countdown_seconds} 秒后自动重启复判")
        else:
            self.countdown_timer.stop()
            self.state.setText("正在自动重启...")

    def init_system_tray(self):
        self.tray_icon = QSystemTrayIcon(self)
        self.tray_icon.setIcon(QIcon("img/icon.png"))
        tray_menu = QMenu(self)
        show_action = QAction("显示主界面", self)
        show_action.triggered.connect(self.restore_from_tray)
        start_action = QAction(self.btnStartCheck.icon(), '启动复判', self)
        start_action.triggered.connect(self.btnStartCheckClk)
        stop_action = QAction(self.btnStopCheck.icon(), '停止复判', self)
        stop_action.triggered.connect(self.btnStopCheckClk)
        quit_action = QAction("退出复判", self)
        quit_action.triggered.connect(self.quit_app)

        # ============== 新增：托盘菜单 开机自启 勾选项 ==============
        self.tray_auto_start_action = QAction("开机自启", self)
        self.tray_auto_start_action.setCheckable(True)
        self.tray_auto_start_action.setChecked(False)
        self.tray_auto_start_action.triggered.connect(self.toggle_auto_start_from_tray)

        tray_menu.addAction(show_action)
        tray_menu.addSeparator()
        self.tray_start = start_action
        self.tray_stop = stop_action
        tray_menu.addAction(start_action)
        tray_menu.addAction(stop_action)
        tray_menu.addSeparator()
        tray_menu.addAction(self.tray_auto_start_action)
        tray_menu.addSeparator()
        tray_menu.addAction(quit_action)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self.tray_icon_activated)
        self.tray_icon.show()

    def toggle_auto_start_from_tray(self, checked):
        """从托盘菜单切换开机自启"""
        if set_auto_start(checked):
            self.autoStart = 1 if checked else 0
            self.saveConfig()
            self.tray_icon.showMessage(
                "提示",
                f"开机自启已{'开启' if checked else '关闭'}",
                QSystemTrayIcon.Information,
                2000
            )
            logger.debug(f"通过托盘菜单{'开启' if checked else '关闭'}开机自启")
        else:
            # 设置失败，恢复勾选状态
            self.tray_auto_start_action.setChecked(not checked)
            QMessageBox.warning(self, "错误", "设置开机自启失败，请检查系统权限")

    def update_tray_auto_start_action(self):
        """同步托盘菜单 开机自启 勾选状态"""
        if hasattr(self, 'tray_auto_start_action'):
            self.tray_auto_start_action.setChecked(bool(self.autoStart))

    def tray_icon_activated(self, reason):
        if reason == QSystemTrayIcon.DoubleClick:
            self.restore_from_tray()

    def restore_from_tray(self):
        # 保留收起前的最大化状态。
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()


    def show_device(self):
        version = self.windowTitle().split('系统')[-1]
        self.deviceLabel.setText(version)
        self.deviceTitle.setText(self.device)
        self.show_configuration()

    def set_running(self, running):
        self._sync_preview()
        self.tray_start.setEnabled(not running)
        self.tray_stop.setEnabled(running)
        self.btnStartCheck.setEnabled(not running)
        self.btnStopCheck.setEnabled(running)
        self.runLabel.show_state('running' if running else 'idle')
        self.imageView.set_running(running)

    def _sync_preview(self):
        visible = self.isVisible() and not self.isMinimized()
        self.runLabel.adjust_motion()
        self.imageView.adjust_motion()
        if self.worker:
            self.worker.preview.enabled.value = visible
        if visible and self.worker:
            if not self.imageTimer.isActive():
                self.imageTimer.start()
        else:
            self.imageTimer.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_preview()
        self.ShowResult()

    def hideEvent(self, event):
        super().hideEvent(event)
        if hasattr(self, 'imageTimer'):
            self._sync_preview()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.WindowStateChange and hasattr(self, 'imageTimer'):
            self._sync_preview()
            if not self.isMinimized():
                self.ShowResult()

    def open_log(self):
        url = QtCore.QUrl.fromLocalFile(str(Path('check.log').resolve()))
        if not QtGui.QDesktopServices.openUrl(url):
            QMessageBox.information(self, '运行日志', url.toLocalFile())

    def toggle_follow(self):
        self.follow = not self.follow
        self.followLog.setText('暂停滚动' if self.follow else '继续滚动')
        self.followLog.setIcon(QIcon(symbol('pause' if self.follow else 'play')))
        if self.follow:
            self.logTextBox.verticalScrollBar().setValue(self.logTextBox.verticalScrollBar().maximum())

    def clear_log_files(self):
        if QMessageBox.question(self, '清理归档日志', '是否删除轮转备份和旧版归档？保留当前 check.log。',
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        paths = list(Path('log').glob('check_*.log'))
        paths.extend(Path(f'check.log.{n}') for n in range(1, BACKUPS+1))
        count = 0
        for path in paths:
            try:
                if path.is_file():
                    path.unlink()
                    count += 1
            except OSError as exc:
                logging.warning('无法清理日志 %s %s', path, exc)
        QMessageBox.information(self, '清理归档日志', f'已清理 {count} 个日志文件')

    def closeEvent(self, event):
        event.ignore()
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.showMinimized()
            return
        self.hide()
        self.tray_icon.showMessage("提示", "AOI复判程序已最小化到系统托盘运行", QSystemTrayIcon.Information, 2000)


    def quit_app(self):
        if QMessageBox.question(self, '退出复判', '确认停止复判并退出程序？',
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            if self.worker:
                self.worker.close()
                self.worker = None
            self.transfer.stop()
            logger.debug('软件退出')
            self.tray_icon.hide()
            QApplication.instance().quit()

    def btnStartCheckClk(self):
        if self.worker or self.checking_start:
            return
        self.user_interacted = True
        self.auto_start_timer.stop()
        self.auto_start_countdown_timer.stop()
        self.restart_timer.stop()
        self.countdown_timer.stop()
        self._check_paths(start=True)

    def _start_worker(self):
        try:
            self.worker = ReviewProcess(self.device, self.imagePath, self.resPath)
        except Exception:
            logging.exception('无法启动复判')
            self.runLabel.show_state('error')
            self.state.setText('启动失败，请检查日志')
            return
        self.set_running(True)
        self.state.setText('正在监控设备输出')
        self.show_device()
        self.dataTimer.start(1000)
        self.ShowResult()
        logger.debug('已启动复判，设备 %s', self.device)

    def btnStopCheckClk(self):
        if self.checking_start:
            self.path_ticket += 1
            self.pending_paths = None
            self.checking_start = False
            self.set_running(False)
            self.state.setText('已取消启动')
            return
        if not self.worker:
            return
        self.worker.close()
        self.worker = None
        self.dataTimer.stop()
        self.show_device()
        self.set_running(False)
        self.show_default_image()
        self.ShowResult()
        logger.debug('已停止复判，启动30秒自动重启')

        self.runLabel.show_state('restart')
        self.countdown_seconds = 30
        self.state.setText('30 秒后自动重启复判')
        self.countdown_timer.start(1000)
        self.restart_timer.start(30000)


    def ShowResult(self):
        if self.worker and not self.worker.process.is_alive():
            status = self.worker.process.exitcode
            self.worker.close()
            self.worker = None
            self.show_device()
            self.set_running(False)
            self.dataTimer.stop()
            self.show_default_image()
            self.runLabel.show_state('error')
            self.state.setText('复判进程已退出，请检查日志')
            logging.error('复判进程已退出，退出码 %s', status)
        if self.worker and self.isVisible() and not self.isMinimized():
            preview = self.worker.preview
            if not self.imageTimer.isActive() or not preview.enabled.value:
                logger.warning('[图片预览] 窗口可见但预览停用，已重新开启')
                self._sync_preview()
            self.preview_ticks += 1
            if self.preview_ticks >= 30:
                self.preview_ticks = 0
                logger.debug('[图片预览] 提交=%s 转换=%s 界面已取帧号=%s 最近显示=%s %s',
                             preview.submitted.value, preview.info[0], preview.last_seen,
                             self.frameTime.text(), self.imageStatus.full)
        # 隐藏时仍检查子进程存活和错误，统计在窗口恢复后增量补齐。
        if self.stats_busy or not self.isVisible() or self.isMinimized():
            return
        try:
            if self.history.signature() == self.last_signature:
                return
        except OSError:
            pass
        self.stats_busy = True
        QtCore.QThreadPool.globalInstance().start(Load(self.history, None, self.stats_ready))

    @QtCore.pyqtSlot(object, str)
    def stats_ready(self, result, error):
        self.stats_busy = False
        if error:
            self.updated.setStyleSheet('color:#ad2536;font-weight:700;')
            self.updated.setText('读取失败，保留上次统计')
            if error != self.stats_error:
                logging.warning('统计刷新失败 %s', error)
            self.stats_error = error
            self.last_signature = object()
            return
        self.stats_error = ''
        self.updated.setStyleSheet('')
        self.last_signature, totals = result
        self.metrics.display(totals)
        if self.last_signature:
            stamp = datetime.fromtimestamp(self.last_signature[3] / 1e9)
            self.updated.setText(stamp.strftime('记录更新   %Y-%m-%d  %H:%M:%S'))
        else:
            self.updated.setText('暂无历史记录')

    def open_settings_dialog(self):
        dialog = SettingsDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            previous = self.imagePath, self.resPath, self.okRange, self.collect, self.device
            self.imagePath, self.resPath = [edit.text().strip() for edit in dialog.paths]
            if dialog.device_combo.currentText() not in RULE_BOOKS:
                self.okRange = float(dialog.ok_range_combo.currentText().strip())
            self.collect = dialog.collect_combo.currentIndex()
            self.device = dialog.device_combo.currentText()
            auto = dialog.auto_start_combo.currentIndex()
            if self.autoStart != auto and set_auto_start(bool(auto)):
                self.autoStart = auto
                self.update_tray_auto_start_action()
            if not self.saveConfig():
                self.imagePath, self.resPath, self.okRange, self.collect, self.device = previous
                dialog.deleteLater()
                return
            cfg = dialog.sync_config()
            if cfg != self.transfer.cfg:
                try:
                    station_sync.save_json(station_sync.CONFIG, cfg)
                    self.transfer.apply(cfg)
                except OSError as exc:
                    QMessageBox.warning(self, '数据回传', f'回传设置保存失败，仍使用原配置。{exc}')
            self.actionMotion.setChecked(dialog.motion_toggle.isChecked())
            if self.worker:
                # 正在使用的设备与路径仍然显示旧值，直到下一次启动。
                self.show_review_options(self.deviceTitle.text())
            else:
                self.show_device()
                self.auto_start_timer.stop()
                self.auto_start_countdown_timer.stop()
                if self.checking_start or not self.user_interacted:
                    self._check_paths(start=self.checking_start)
                elif not self.restart_timer.isActive():
                    self.runLabel.show_state('idle')
                    self.state.setText('设置已保存，等待启动')
        dialog.deleteLater()

    def open_samples(self):
        args = [] if getattr(sys, 'frozen', False) else [str(SCRIPT_PATH)]
        started, _ = QtCore.QProcess.startDetached(sys.executable, args + ['--workbench'], str(APP_DIR))
        if not started:
            QMessageBox.warning(self, 'AI 工作台', '无法启动独立工作台进程')

    def open_data_query_dialog(self):
        dialog = DataQueryDialog(self)
        dialog.exec_()
        dialog.deleteLater()

    def show_default_image(self):
        self.show_frame(QPixmap(), '', '等待输入')

    def update_display_image(self):
        if not self.worker or not self.isVisible() or self.isMinimized():
            return
        frame = self.worker.preview.take()
        if frame:
            data, width, height, caption, captured = frame
            image = QtGui.QImage(data, width, height, width * 3, QtGui.QImage.Format_RGB888)
            result, separator, filename = caption.partition('   /   ')
            self.show_frame(QPixmap.fromImage(image), result if separator else '', filename or caption,
                            datetime.fromtimestamp(captured).strftime('%H:%M:%S'))

    def show_custom_error_message(self, error_line):
        if self.error_dialog_is_visible:
            return
        if error_line == self.last_error_message:
            return
        try:
            self.error_dialog_is_visible = True
            self.last_error_message = error_line
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("错误提示")
            safe_error_text = error_line.replace("<", "&lt;").replace(">", "&gt;")
            msg_box.setText(f"""
                <h3 style='color: #ad2536; font-weight: bold; font-size: 16px;'>⚠️ 检测到新的ERROR</h3>
                <p style='font-size: 12px; color: #333;'>请立即检查日志中的以下错误：</p>
                <pre style='background-color:#F5F5F5; border-radius:4px; padding:8px; font-size:11px; color:black; white-space: pre-wrap;'>{safe_error_text}</pre>
            """)
            msg_box.setTextFormat(Qt.RichText)
            msg_box.exec_()
        finally:
            self.error_dialog_is_visible = False


    def update_log(self):
        if not self.follow or not self.isVisible() or self.isMinimized():
            error = self.screen_log.pop_error()
            if error:
                self.show_custom_error_message(error)
            return
        lines, error = self.screen_log.drain()
        if lines:
            self.logTextBox.append_lines(lines)
        if error:
            self.show_custom_error_message(error)

    def readConfig(self, path):
        if not os.path.exists(path):
            QMessageBox.critical(self, "错误", f"找不到配置文件: {path}")
            return "", "", "0.9", "1", "神州", "0"
        config = {}
        try:
            text, _ = read_config_text(path)
            for line in text.splitlines():
                if '=' in line:
                    key, value = line.split('=', 1)
                    config[key.strip()] = value.strip()
        except Exception as e:
            logging.error(f"读取配置文件失败: {e}")
            return "", "", "0.9", "1", "神州", "0"
        imagePath = config.get('ImagePath', '')
        resultPath = config.get('ResultPath', '')
        okRange = config.get('okRange', '0.9')
        collect = config.get('collect', '1')
        device = config.get('Device', '神州')
        autoStart = config.get('AutoStart', '0')
        return imagePath, resultPath, okRange, collect, device, autoStart

    def saveConfig(self):
        fields_to_save = {
            "ImagePath": self.imagePath,
            "ResultPath": self.resPath,
            "okRange": str(self.okRange),
            "collect": str(self.collect),
            "Device": self.device,
            "AutoStart": str(self.autoStart)
        }
        path = Path(self.configFilePath)
        temp = None
        try:
            original, encoding = read_config_text(path) if path.exists() else ('', 'gbk')
            lines = []
            written = set()
            for line in original.splitlines():
                key = line.partition('=')[0].strip()
                if key in fields_to_save:
                    if key in written:
                        continue
                    written.add(key)
                    line = f'{key}={fields_to_save[key]}'
                lines.append(line)
            lines.extend(f'{key}={value}' for key, value in fields_to_save.items() if key not in written)
            content = ('\n'.join(lines) + '\n').encode(encoding)
            # 子进程可能正在读取阈值，不能让它读到被截断或只写了一半的配置。
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temp = Path(output.name)
                output.write(content)
            os.replace(temp, path)
            temp = None
            logger.debug('配置文件 %s 已更新', path)
            return True
        except (OSError, UnicodeError) as exc:
            logging.error('保存配置文件失败 %s', exc)
            return False
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError as exc:
                    logging.warning('清理临时配置失败 %s', exc)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    # 从仓库根目录或快捷方式启动时也只读写当前版本目录。
    os.chdir(APP_DIR)
    app = QtWidgets.QApplication(sys.argv)
    if sys.platform == 'win32':
        app.setFont(QtGui.QFont("Microsoft YaHei UI", 10))
    app.setWindowIcon(QIcon("img/icon.png"))
    if '--workbench' in sys.argv:
        lock = QtCore.QLockFile(str(APP_DIR / 'workbench.lock'))
        if not lock.tryLock(50):
            QMessageBox.information(None, 'AI 工作台', '工作台已打开，或程序目录不可写。')
            sys.exit(0)
        try:
            from sample_view import SampleDialog
            dialog = SampleDialog()
            dialog.showMaximized()
            app.exec_()
        except Exception as exc:
            QMessageBox.critical(None, 'AI 工作台', str(exc))
        finally:
            lock.unlock()
        sys.exit(0)
    app.setQuitOnLastWindowClosed(False)
    shared_mem = QtCore.QSharedMemory("Benchuang_AOI_Judge_System_Unique_Key")
    if shared_mem.attach():
        msg = QtWidgets.QMessageBox()
        msg.setWindowTitle("警告")
        msg.setText("检测到软件已在运行中，不允许重复打开！")
        msg.setIcon(QtWidgets.QMessageBox.Warning)
        msg.setStyleSheet(STYLE)
        msg.exec_()
        sys.exit(0)
    shared_mem.create(1)
    window = PyQtMainEntry()
    window.show()
    sys.exit(app.exec_())
