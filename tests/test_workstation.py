"""在临时目录内操作真实 Qt 控件。无需桌面、现场配置和设备共享盘。"""
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtTest import QTest

import main
from history_store import write_to_history
from history_view import DataQueryDialog
from review_log import ScreenLog
from window_bar import WindowButton


def _preview_source(buffer, next_frame, stop):
    import numpy as np
    from review_preview import connect, publish
    connect(buffer)
    for value in range(40):
        publish('same.jpg', 'AIOK', np.full((33, 51, 3), value, dtype=np.uint8))
    if next_frame.wait(10):
        publish('same.jpg', 'AIOK', np.full((33, 51, 3), 210, dtype=np.uint8))
    stop.wait(10)


class WorkstationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        for name in ('输入', '输出'):
            Path(name).mkdir()
        Path('config.txt').write_text(
            'Device=神州\nImagePath=输入\nResultPath=输出\nokRange=0.835\n'
            'collect=0\nAutoStart=0\nmax=17\nshopfloor=W:\\AOI_XML\n', encoding='gbk')
        for target, value in [('main.is_auto_start_enabled', False),
                              ('main.configure', ScreenLog()),
                              ('main.QSystemTrayIcon.show', None)]:
            mock = patch(target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)
        self.win = main.PyQtMainEntry()
        self.addCleanup(self.dispose)
        self.win.show_custom_error_message = Mock()
        self.win.show()
        self.wait(lambda: self.win.auto_start_timer.isActive() and not self.win.stats_busy)

    def dispose(self):
        self.win.hide()
        self.win.deleteLater()
        QtCore.QThreadPool.globalInstance().waitForDone(3000)
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def wait(self, predicate):
        end = time.monotonic() + 4
        while not predicate() and time.monotonic() < end:
            QTest.qWait(10)
        self.assertTrue(predicate())

    @patch.object(main.QtGui.QDesktopServices, 'openUrl', return_value=True)
    def test_open_selected_rule_book(self, open_url):
        dialog = main.SettingsDialog(self.win)
        dialog.ok_range_combo.setEditText('invalid')
        for device, book in [('奔创SMTv2', 'benchuangV2.xlsx'), ('奔创SMT', 'benchuangV4.xlsx')]:
            dialog.device_combo.setCurrentText(device)
            self.assertTrue(dialog.ok_range_combo.isHidden())
            self.assertTrue(dialog.save_button.isEnabled())
            self.assertFalse(dialog.rule_button.isHidden())
            self.assertEqual(dialog.range_label.text(), '复判规则')
            caption = 'XML 路径' if device == '奔创SMT' else '结果路径'
            self.assertEqual(dialog.result_caption.text(), caption)
            self.assertIn(book, dialog.rule_button.text())
            dialog.rule_button.click()
            open_url.assert_called_once_with(QtCore.QUrl.fromLocalFile(str(main.APP_DIR / book)))
            open_url.reset_mock()
            self.win.device = device
            self.win.show_device()
            self.assertEqual(self.win.thresholdLabel.text(), '复判规则')
            self.assertTrue(self.win.thresholdValue.isHidden())
            self.assertEqual(self.win.resultCaption.text(), caption)
            self.assertEqual(self.win.ruleLink.text(), book)
            self.win.ruleLink.click()
            open_url.assert_called_once_with(QtCore.QUrl.fromLocalFile(str(main.APP_DIR / book)))
            open_url.reset_mock()
        self.win.device = '神州'
        self.win.show_device()
        self.assertTrue(self.win.ruleLink.isHidden())
        self.assertEqual(self.win.thresholdLabel.text(), 'OK 范围')
        self.assertEqual(self.win.thresholdValue.text(), '0.835')
        dialog.device_combo.setCurrentText('神州')
        self.assertTrue(dialog.rule_button.isHidden())
        self.assertEqual(dialog.range_label.text(), 'OK 范围')
        self.assertFalse(dialog.ok_range_combo.isHidden())
        self.assertFalse(dialog.save_button.isEnabled())

    @patch.object(main.QMessageBox, 'warning')
    @patch.object(main.QtGui.QDesktopServices, 'openUrl', return_value=False)
    def test_rule_book_open_errors(self, open_url, warning):
        dialog = main.SettingsDialog(self.win)
        dialog.device_combo.setCurrentText('奔创SMT')
        with patch.object(main, 'APP_DIR', Path.cwd()):
            dialog.rule_button.click()
            open_url.assert_not_called()
            self.assertIn('benchuangV4.xlsx', warning.call_args.args[2])
        dialog.rule_button.click()
        open_url.assert_called_once()
        self.assertEqual(warning.call_args.args[1], '无法打开规则表')

    def test_settings_range_and_saved_config(self):
        dialog = main.SettingsDialog(self.win)
        for value in ('', '-0.1', '1.0001', 'NaN', 'inf', 'bad', '0,8'):
            dialog.ok_range_combo.setEditText(value)
            self.assertFalse(dialog.save_button.isEnabled(), value)
        for value in ('0', '1', '.75', '0.835'):
            dialog.ok_range_combo.setEditText(value)
            self.assertTrue(dialog.save_button.isEnabled(), value)

        def edit():
            dlg = self.app.activeModalWidget()
            dlg.ok_range_combo.setEditText('0.9125')
            dlg.collect_combo.setCurrentIndex(1)
            dlg.motion_toggle.setChecked(False)
            dlg.save_button.click()
        QtCore.QTimer.singleShot(0, edit)
        self.win.actionSettings.trigger()
        text, encoding = main.read_config_text('config.txt')
        self.assertEqual(encoding, 'gbk')
        for field in ('okRange=0.9125', 'collect=1', 'max=17', 'shopfloor=W:\\AOI_XML'):
            self.assertIn(field, text)
        self.assertFalse(self.win.actionMotion.isChecked())
        self.assertFalse(self.win.imageView.motion_enabled)
        self.win.motion_settings.sync()
        self.assertIn('motion=false', Path('interface.ini').read_text())

    def test_sync_settings_and_background(self):
        w = self.win
        dest = Path.cwd() / '回传'
        entered, release = threading.Event(), threading.Event()

        def slow(cfg, cancel):
            entered.set()
            release.wait(3)
            return 'ok'

        def enable():
            d = self.app.activeModalWidget()
            d.pages.setCurrentIndex(1)
            d.sync_enabled.setChecked(True)
            d.sync_path.setText(str(dest))
            d.unit.setCurrentText('分钟')
            d.every.setValue(15)
            d.save_button.click()

        with patch('station_sync.transfer', side_effect=slow):
            try:
                QtCore.QTimer.singleShot(0, enable)
                w.actionSettings.trigger()
                self.wait(entered.is_set)
                cfg = main.station_sync.settings()
                self.assertEqual(cfg['path'], str(dest))
                self.assertEqual((cfg['every'],cfg['unit']), (15, '分钟'))
                self.assertTrue(cfg['enabled'])
                dialog = main.SettingsDialog(w)
                self.assertFalse(dialog.send_now.isEnabled())
                dialog.sync_enabled.setChecked(False)
                dialog.reject()
                self.assertTrue(w.transfer.cfg['enabled'])
            finally:
                release.set()
                w.transfer.stop()
                w.transfer.worker.join(2)

    def test_cancel_pending_check_ignores_late_success(self):
        block = threading.Event()
        entered = threading.Event()
        def slow(path):
            entered.set()
            block.wait(3)
            return True
        w = self.win
        with patch('main.os.path.isdir', side_effect=slow), patch('main.ReviewProcess') as start:
            w.btnStartCheck.click()
            self.wait(entered.is_set)
            self.assertEqual(w.runLabel.last_key, 'checking')
            w.btnStopCheck.click()
            block.set()
            QTest.qWait(80)
            self.assertEqual(w.runLabel.last_key, 'idle')
            self.assertTrue(w.btnStartCheck.isEnabled())
            start.assert_not_called()

    def test_start_stop_tray_and_worker_exit(self):
        w = self.win
        with patch('main.ReviewProcess') as start:
            worker = start.return_value
            worker.preview.take.return_value = None
            w.auto_start_timer.start(10)
            self.wait(lambda: w.worker is not None)
            self.assertEqual(w.runLabel.last_key, 'running')
            self.assertTrue(w.imageView.scan.isActive())
            self.assertTrue(w.imageTimer.isActive())
            w.actionMotion.trigger()
            self.assertFalse(w.imageView.scan.isActive())
            self.assertFalse(w.runLabel.timer.isActive())
            w.actionMotion.trigger()
            w.hide()
            self.assertFalse(worker.preview.enabled.value)
            self.assertFalse(w.imageTimer.isActive())
            w.restore_from_tray()
            self.wait(lambda: w.imageTimer.isActive() and w.imageView.scan.isActive())
            w.tray_stop.trigger()
            worker.close.assert_called_once()
            self.assertTrue(w.restart_timer.isActive())
            self.assertEqual(w.runLabel.last_key, 'restart')
            self.assertFalse(w.imageView.scan.isActive())
            w.restart_timer.start(10)
            self.wait(lambda: w.worker is not None)
            self.assertEqual(start.call_count, 2)
            worker.process.is_alive.return_value = False
            with self.assertLogs(level=logging.ERROR):
                w.ShowResult()
            self.assertIsNone(w.worker)
            self.assertTrue(w.btnStartCheck.isEnabled())
            self.assertEqual(w.runLabel.last_key, 'error')

    def test_window_buttons_and_tray_fallback(self):
        w = self.win
        controls = {b.kind:b for b in w.findChildren(WindowButton)}
        controls['max'].click()
        self.wait(w.isMaximized)
        self.assertTrue(all(g.isHidden() for g in w.titleBar.grips))
        controls['max'].click()
        self.wait(lambda: not w.isMaximized())
        controls['min'].click()
        self.wait(w.isMinimized)
        w.restore_from_tray()
        self.wait(lambda: not w.isMinimized())
        with patch('main.QSystemTrayIcon.isSystemTrayAvailable', return_value=False):
            controls['close'].click()
            self.wait(w.isMinimized)
        w.restore_from_tray()
        with patch('main.QSystemTrayIcon.isSystemTrayAvailable', return_value=True), \
                patch('main.QSystemTrayIcon.showMessage'):
            controls['close'].click()
            self.assertTrue(w.isHidden())

    def test_review_filter_does_not_hide_alerts_or_discard_history(self):
        w = self.win
        w.show_review_options('奔创SMTv2')
        for level, msg in [(logging.DEBUG, '软件启动'), (logging.DEBUG, '单板 NG 汇总 OK'),
                           (logging.DEBUG, '[心跳] 空闲'), (logging.INFO, 'a.jpg OK'),
                           (logging.INFO, 'b.jpg NG'), (logging.ERROR, '异常'), (logging.WARNING, '警告')]:
            w.screen_log.handle(logging.LogRecord('test', level, '', 0, msg, (), None))
        w.update_log()
        text = w.logTextBox.toPlainText
        self.assertEqual(len(text().splitlines()), 2)
        self.assertIn('a.jpg OK', text())
        self.assertIn('b.jpg NG', text())
        w.show_custom_error_message.assert_called_once()
        for level, count in [('DEBUG', 7), ('INFO', 4), ('WARNING', 2), ('ERROR', 1)]:
            w.logFilter.setCurrentIndex(w.logFilter.findData(level))
            self.assertEqual(len(text().splitlines()), count)
            self.assertIn('异常', text())
        w.show_review_options('神州')
        self.assertIn('软件启动', text())
        w.show_review_options('奔创SMT')
        self.assertEqual(len(text().splitlines()), 2)

    def test_paused_log_catches_up_and_reports_errors(self):
        w = self.win
        w.followLog.click()
        for i in range(450):
            w.screen_log.handle(logging.LogRecord('test', logging.ERROR if not i else logging.INFO,
                                                  '', 0, 'board-%04d' % i, (), None))
        w.update_log()
        self.assertNotIn('board-', w.logTextBox.toPlainText())
        w.show_custom_error_message.assert_called_once()
        w.followLog.click()
        w.update_log()
        self.assertEqual(w.logTextBox.blockCount(), 300)
        self.assertIn('board-0449', w.logTextBox.toPlainText())
        w.show_custom_error_message.assert_called_once()

    def test_history_background_refresh_filter_and_pagination(self):
        for i in range(501):
            write_to_history('批次', 'prog', str(i), '1@374', 'L_LIFT', 'OK')
        w = self.win
        w.ShowResult()
        self.wait(lambda: not w.stats_busy)
        self.assertEqual(w.metrics.previous[0], (501,501,501,501,501,501))
        dlg = DataQueryDialog(w)
        dlg.show()
        self.wait(dlg.query_button.isEnabled)
        self.assertEqual(dlg.model.rowCount(), 500)
        dlg.next_page.click()
        self.wait(dlg.query_button.isEnabled)
        self.assertEqual(dlg.model.rowCount(), 1)
        dlg.filter_combo.setCurrentText('单板条码')
        dlg.filter_input.setText('498')
        dlg.query_button.click()
        self.wait(dlg.query_button.isEnabled)
        self.assertEqual(dlg.model.rows[0][2], '498')
        self.assertEqual(dlg.metrics.previous[0], (1,)*6)
        dlg.start_date_edit.setDate(dlg.end_date_edit.date().addDays(1))
        dlg.query_button.click()
        self.assertIn('不能晚于', dlg.message.text())
        dlg.close()

    def test_failed_config_replace_keeps_previous_values(self):
        w = self.win
        original = Path('config.txt').read_bytes()

        def change():
            dlg = self.app.activeModalWidget()
            dlg.ok_range_combo.setEditText('0.99')
            dlg.save_button.click()

        with patch('main.os.replace', side_effect=PermissionError), self.assertLogs(level=logging.ERROR):
            QtCore.QTimer.singleShot(0, change)
            w.actionSettings.trigger()
        self.assertEqual(Path('config.txt').read_bytes(), original)
        self.assertEqual(float(w.okRange), .835)
        self.assertEqual(w.thresholdValue.text(), '0.835')

    def test_preview_stops_scan_and_only_shows_latest_frame(self):
        import multiprocessing
        import numpy as np
        from review_preview import PreviewBuffer, _render

        w = self.win
        buffer = PreviewBuffer(multiprocessing.get_context('spawn'))
        with patch('main.ReviewProcess') as start, patch('review_preview._channel', buffer):
            start.return_value.preview = buffer
            w.btnStartCheck.click()
            self.wait(lambda: w.imageView.scan.isActive())
            img = np.full((810, 1080, 3), (5, 20, 220), dtype=np.uint8)
            _render('a.jpg', 'AIOK', img, None, time.time())
            _render('中文.jpg', 'AING', img, None, time.time())
            self.wait(lambda: w.frameResult.key == 'NG')
            self.assertEqual(w.imageStatus.full, '中文.jpg')
            self.assertTrue(w.imageStatus.copy_action.isEnabled())
            self.assertIsNone(buffer.take())
            self.assertFalse(w.imageView.scan.isActive())
            self.assertTrue(w.runLabel.timer.isActive())
            self.assertEqual(w.imageView.picture.size(), QtCore.QSize(960, 720))
            self.assertEqual(w.imageView.picture.toImage().pixelColor(3, 4).getRgb(), (220,20,5,255))
            w.btnStopCheck.click()
            self.assertTrue(w.imageView.picture.isNull())
            self.assertFalse(w.imageStatus.copy_action.isEnabled())

    def test_preview_recovers_after_hide_and_updates_same_name_and_result(self):
        import multiprocessing
        from review_preview import PreviewBuffer
        ctx = multiprocessing.get_context('spawn')
        buffer = PreviewBuffer(ctx)
        request, stop = ctx.Event(), ctx.Event()
        source = ctx.Process(target=_preview_source, args=(buffer, request, stop))
        w = self.win
        with patch('main.ReviewProcess') as start:
            start.return_value.preview = buffer
            w.btnStartCheck.click()
            self.wait(lambda: w.imageTimer.isActive())
            w.hide()
            source.start()
            try:
                self.wait(lambda: buffer.submitted.value == 40)
                self.assertEqual(buffer.info[0], 0)
                w.restore_from_tray()
                self.wait(lambda: w.imageStatus.full == 'same.jpg')
                self.assertEqual(w.imageView.picture.toImage().pixelColor(2, 2).red(), 39)
                w.showMinimized()
                self.wait(lambda: not buffer.enabled.value and not w.imageTimer.isActive())
                request.set()
                self.wait(lambda: buffer.submitted.value == 41)
                w.showNormal()
                self.wait(lambda: w.imageTimer.isActive() and buffer.enabled.value)
                self.wait(lambda: w.imageView.picture.toImage().pixelColor(2, 2).red() == 210)
                self.assertEqual(buffer.last_seen, buffer.info[0])
                self.assertEqual(w.frameResult.key, 'OK')
                w.imageTimer.stop()
                buffer.enabled.value = False
                self.wait(lambda: w.imageTimer.isActive() and buffer.enabled.value)
            finally:
                request.set()
                stop.set()
                source.join(3)
                if source.is_alive():
                    source.terminate()
                    source.join()
                w.btnStopCheck.click()
            self.assertEqual(source.exitcode, 0)
