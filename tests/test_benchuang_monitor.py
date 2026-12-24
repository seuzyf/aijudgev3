"""验证 Image 维护和 NGBuffer 消费的隔离，以及写回失败后的恢复。"""
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch


class MonitorTest(unittest.TestCase):
    def setUp(self):
        with patch.object(logging.root, 'handlers', [logging.NullHandler()]), \
                patch('onnxruntime.InferenceSession'):
            import benchuangv2
        self.v2 = benchuangv2
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / 'queue.csv'
        self.header = 'Key, Board path\n'
        self.first = '20261216010101@NG@'
        self.src.write_text(self.header)

    def test_blocked_image_scan_does_not_block_queue(self):
        v2 = self.v2
        entered, release = threading.Event(), threading.Event()

        def scan(path, cache):
            entered.set()
            release.wait(5)
            return []

        with patch.object(v2, '_scan_image_root_manual', side_effect=scan), \
                patch.object(v2, 'POLL_SECONDS', .05), patch.object(v2, '_board_index', {}), \
                v2._Monitor(str(self.src), str(self.root/'Image')) as monitor:
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(monitor.next_records(True), [])
                self.src.write_text(self.header + f'0, {self.first}\n')
                monitor.request.set()
                monitor.refresh.set()
                self.assertEqual(monitor.samples.get(timeout=2), [('0', self.first)])
            finally:
                release.set()

    def test_read_retries_access_denied_but_never_returns_empty_on_denial(self):
        v2 = self.v2
        locked = OSError('locked')
        locked.winerror = 32
        with patch.object(v2.time, 'sleep') as sleep, patch.object(
                v2, '_read_buffer_once', side_effect=[PermissionError(), locked, b'data']):
            self.assertEqual(v2._read_bytes(self.src), b'data')
            self.assertEqual(sleep.call_count, 2)
        with patch.object(v2.time, 'sleep'), patch.object(
                v2, '_read_buffer_once', side_effect=PermissionError()) as read:
            with self.assertRaises(PermissionError):
                v2._read_bytes(self.src)
            self.assertEqual(read.call_count, 4)
        self.assertIsNone(v2._read_bytes(self.root / 'missing.csv'))

    def test_errno13_warning_is_throttled_and_never_triggers_popup_during_retry(self):
        from review_log import ScreenLog
        v2 = self.v2
        screen = ScreenLog()
        denied = PermissionError(13, 'Permission denied', str(self.src))
        with patch.object(v2.logger, 'handlers', [screen]), patch.object(v2.time, 'sleep'), \
                patch.object(v2.time, 'monotonic', side_effect=[1, 2, 3, 32]), \
                patch.object(v2, '_read_buffer_once', side_effect=[denied, denied, denied, b'ok', denied, b'ok']):
            self.assertEqual(v2._read_bytes(self.src), b'ok')
            lines, popup = screen.drain()
            self.assertIsNone(popup)
            self.assertEqual(sum('WARNING' in line and 'Errno 13' in line for line in lines), 1)
            self.assertEqual(v2._read_bytes(self.src), b'ok')
            self.assertIn('WARNING', screen.drain()[0][0])

    def test_denied_candidate_recheck_does_not_move_or_raise_to_main_loop(self):
        v2 = self.v2
        folder = self.root / 'Image' / '20261216010101'
        folder.mkdir(parents=True)
        (folder / 'Total result OK.xml').touch()
        with patch.object(v2, 'wait_io_for_path'), patch.object(v2.time, 'sleep'), \
                patch.object(v2, '_read_buffer_once', side_effect=PermissionError(13, 'Permission denied')), \
                patch.object(v2, 'sync_and_move_board_packages') as move, self.assertLogs(level='WARNING') as logs:
            v2._handle_candidate(('原生OK', folder.name, str(folder)), str(self.root),
                                 str(self.root / 'target'), str(self.src), 0)
            move.assert_not_called()
            self.assertTrue(all(record.levelno == logging.WARNING for record in logs.records))

    def test_denied_target_read_does_not_overwrite_destination_or_clear_source(self):
        v2 = self.v2
        dst = self.root / 'target.csv'
        dst.write_text(self.header + '1, other@NG@\n')
        self.src.write_text(self.header + f'0, {self.first}\n')
        before = (dst.read_bytes(), self.src.read_bytes())
        batch = dict(items=[(('0', self.first), True)], delivered=False)
        with patch.object(v2.time, 'sleep'), patch.object(
                v2, '_read_buffer_once', side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                v2._deliver_batch(str(self.src), str(dst), batch, str(self.root / 'pending.json'))
        self.assertFalse(batch['delivered'])
        self.assertEqual(before, (dst.read_bytes(), self.src.read_bytes()))

    def test_locked_replace_rechecks_content_and_cleans_temp(self):
        v2 = self.v2
        original = self.src.read_bytes()
        def concurrent_append(*args):
            with self.src.open('a') as stream:
                stream.write('1, other@NG@\n')
            raise PermissionError('locked')
        with patch.object(v2.time, 'sleep'), patch.object(
                v2.os, 'replace', side_effect=concurrent_append) as replace:
            self.assertFalse(v2._write_buffer(str(self.src), [], original))
            self.assertEqual(replace.call_count, 1)
        self.assertIn('other@NG@', self.src.read_text())
        self.assertEqual(list(self.root.glob('.tmp_*.csv')), [])

    @unittest.skipUnless(os.name == 'nt', '需要 Windows 文件共享语义')
    def test_windows_read_handle_allows_device_replace(self):
        replacement = self.root / 'device.csv'
        replacement.write_bytes(b'new')
        with open(self.src, 'rb', opener=self.v2._shared_buffer_opener) as reader:
            replacement.replace(self.src)
            self.assertEqual(reader.read(), self.header.encode().replace(b'\n', os.linesep.encode()))
        self.assertEqual(self.v2._read_bytes(self.src), b'new')

    def test_windows_opener_shares_delete_and_closes_handle_on_conversion_failure(self):
        with patch.dict('sys.modules', {'_winapi': unittest.mock.Mock(), 'msvcrt': unittest.mock.Mock()}):
            import _winapi
            import msvcrt
            _winapi.CreateFile.return_value = 42
            msvcrt.open_osfhandle.side_effect = OSError('conversion failed')
            with patch.object(self.v2.os, 'O_BINARY', 0, create=True), self.assertRaises(OSError):
                self.v2._shared_buffer_opener('queue.csv', 0)
            _winapi.CreateFile.assert_called_once_with('queue.csv', 0x80000000, 7, 0, 3, 0, 0)
            _winapi.CloseHandle.assert_called_once_with(42)

    def test_replay_after_locked_source_keeps_concurrent_append(self):
        v2 = self.v2
        self.src.write_text(self.header + f'0, {self.first}\n')
        src = str(self.src)
        dst = str(self.root / 'result.csv')
        journal = str(self.root / 'pending.json')
        batch = dict(items=[(('0', self.first), True)], delivered=False, source=src, target=dst)
        write = v2._write_buffer

        def simulate_lock(path, records, expected):
            return False if path == src else write(path, records, expected)

        with patch.object(v2, '_write_buffer', side_effect=simulate_lock):
            self.assertFalse(v2._deliver_batch(src, dst, batch, journal))
        self.assertIn('@OK@', Path(dst).read_text(encoding='utf-8-sig'))
        # 维修站已取走目标记录，设备又追加了新板。
        Path(dst).write_text(self.header)
        with self.src.open('a') as out:
            out.write('1, 20261216010102@NG@\n')
        pending = json.loads(Path(journal).read_text(encoding='utf-8'))
        with patch.object(v2, '_ledger', self.ledger()):
            self.assertTrue(v2._deliver_batch(src, dst, pending, journal))
            self.assertEqual(v2._pending_inspections([('0', self.first)], src, set()), [])
        self.assertFalse(Path(journal).exists())
        self.assertEqual(v2._parse_buffer(Path(dst).read_bytes()), [])
        self.assertEqual(v2._parse_buffer(self.src.read_bytes()), [('1', '20261216010102@NG@')])

    def test_retest_identity_and_expiry(self):
        v2 = self.v2
        first = ('0', self.first + 'BOARD123')
        retest = ('0', '20261216010102@NG@BOARD123')
        other = ('0', self.first + 'BOARD456')
        with patch.object(v2, '_ledger', self.ledger()):
            v2._mark_ngbuffer_consumed([first], self.src)
            v2._ledger.close()
            v2._ledger = self.ledger()
            self.assertIsNotNone(v2._ledger.lookup('queue', v2._inspection_id(self.src, first[1])))
            reported = set()
            with self.assertLogs(v2.logger, 'INFO') as logs:
                for _ in range(2):
                    rows = [('7', first[1]), retest, other]
                    self.assertEqual(v2._pending_inspections(rows, self.src, reported), [retest, other])
            self.assertEqual(len(logs.records), 1)
            self.assertIn('检测时间=20261216010101', logs.output[0])
            self.assertEqual(v2._pending_inspections([first], self.root/'other.csv', set()), [first])
            with patch.object(v2, '_NGBUFFER_CONSUMED_MAX_AGE', 0):
                self.assertEqual(v2._pending_inspections([first], self.src, reported), [first])

    def test_legacy_exact_match_expires_without_new_writes(self):
        import hashlib
        import time
        v2 = self.v2
        row = ('0', self.first)
        old = hashlib.md5('|'.join(row).encode()).hexdigest()
        now = time.time()
        (self.root/'ngbuffer_consumed.json').write_text(json.dumps({old: now}))
        (self.root/'ok_handled.json').write_text(json.dumps({'20261216010101': now}))
        with patch.object(v2, '_ledger', self.ledger()):
            self.assertTrue(v2._is_ok_board_handled('20261216010101'))
            self.assertEqual(v2._pending_inspections([row], self.src, set()), [])
            with patch.object(time, 'time', return_value=now + 8 * 86400):
                self.assertFalse(v2._is_ok_board_handled('20261216010101'))
                self.assertEqual(v2._pending_inspections([row], self.src, set()), [row])
                v2._mark_ok_board_handled('20261216010102')
            v2._ledger.close()
            v2._ledger = self.ledger()
            self.assertIsNone(v2._ledger.lookup('queue', old))

    def ledger(self):
        ledger = self.v2.BoardLedger(self.root)
        self.addCleanup(ledger.close)
        return ledger

    def test_incremental_scan_checks_new_boards_and_preserves_parents(self):
        v2 = self.v2
        image = self.root / 'Image'
        lot = image / 'group' / 'product' / 'lot'
        lot.mkdir(parents=True)
        cache = {}
        self.assertEqual(v2._scan_image_root_manual(str(image), cache), [])
        with patch.object(v2, '_subdirs', wraps=v2._subdirs) as scan:
            self.assertEqual(v2._scan_image_root_manual(str(image), cache), [])
            scan.assert_not_called()
        board = lot / '20261216010101'
        board.mkdir()
        os.utime(lot, (1000000, 1000000))
        self.assertEqual(v2._scan_image_root_manual(str(image), cache), [(board.name, str(board))])
        self.assertTrue(v2._clean_source_board(str(board)))
        self.assertTrue(lot.is_dir())
        self.assertFalse(board.exists())

    def test_still_writing_ng_is_deferred_and_duplicate_rows_share_one_review(self):
        v2 = self.v2
        records = [('0', self.first), ('3', self.first)]
        board = self.root / 'Image' / self.first[:14]
        board.mkdir(parents=True)
        (board/'Total result NG.xml').write_text('<total><PartData>' + '<WindowData><ENABLE>true</ENABLE></WindowData>' * 2 + '</PartData></total>')
        done, cooldown = [], {}
        with patch.object(v2, '_ledger', self.ledger()), patch.object(v2.time, 'sleep'), \
                patch.object(v2, 'get_folder_signature', side_effect=[1, 2, 3, 4, 4, 4, 4, 4]), \
                patch.object(v2, 'process_single_xml', return_value=False) as infer, \
                patch.object(v2, 'sync_and_move_board_packages', return_value=True) as move:
            args = (records, done, {}, cooldown, unittest.mock.Mock(buffer_src=self.src), str(self.root),
                    str(self.root/'dst'), '', '', (.8, 0, 1, '', 2), None)
            v2._process_records(*args)
            self.assertFalse(done)
            self.assertIn(board.name, cooldown)
            move.assert_not_called()
            infer.assert_not_called()
            cooldown.clear()
            v2._process_records(*args)
            move.assert_not_called()
            infer.assert_not_called()
            self.src.write_text(self.header + f'0, {self.first}\n3, {self.first}\n')
            v2._process_records(*args)
            move.assert_called_once()
            infer.assert_called_once()
            self.assertEqual(done, [(row, False) for row in records])

    def test_obsolete_debug_setting_is_ignored_and_not_created(self):
        v2 = self.v2
        path = self.root / 'config.txt'
        with patch.object(v2, '_last_config_mtime', 0), patch.object(v2, '_cached_config', None):
            v2.read_threshold_from_config(path)
            self.assertNotIn('debug=', path.read_text(encoding='utf-8-sig'))
            path.write_text('debug=1\ncollect=2\nlag=0.5\nshopfloor=out\nmax=9\n')
            self.assertEqual(v2.read_threshold_from_config(path), (.5, 2, .5, 'out', 9))

    def test_max_skips_only_above_limit(self):
        v2 = self.v2
        board = self.root / 'Image' / self.first[:14]
        board.mkdir(parents=True)
        (board / 'Total result NG.xml').write_text(
            '<total><PartData>' + '<WindowData><ENABLE>true</ENABLE></WindowData>' * 2 + '</PartData></total>')
        self.src.write_text(self.header + f'0, {self.first}\n')
        with patch.object(v2, '_ledger', self.ledger()), patch.object(v2, 'wait_io_for_path', return_value=True), \
                patch.object(v2, 'process_single_xml', return_value=True) as infer, \
                patch.object(v2, 'sync_and_move_board_packages', return_value=True):
            for limit, expected in [(1, False), (2, True), (0, True)]:
                done = []
                infer.reset_mock()
                v2._process_records([('0', self.first)], done, {}, {}, unittest.mock.Mock(buffer_src=self.src),
                                    str(self.root), str(self.root/'dst'), '', '', (.8, 0, 1, '', limit), None)
                self.assertEqual(infer.called, expected)
                self.assertEqual(done, [(('0', self.first), expected)])

    def test_original_ok_candidate_still_moves_without_queue_entry(self):
        v2 = self.v2
        folder = self.root / 'Image' / '20261216010101'
        folder.mkdir(parents=True)
        (folder/'Total result OK.xml').touch()
        with patch.object(v2, '_ledger', self.ledger()), patch.object(v2, 'wait_io_for_path') as wait, \
                patch.object(v2, 'sync_resultdata_for_board'), \
                patch.object(v2, 'sync_and_move_board_packages', return_value=True) as move:
            v2._handle_candidate(('原生OK', folder.name, str(folder)), str(self.root),
                                 str(self.root/'dst'), str(self.src), 1)
            wait.assert_called_once_with(str(folder), 1)
            move.assert_called_once()
            self.assertTrue(v2._is_ok_board_handled(folder.name))

    def test_queue_ok_moves_once_and_keeps_equipment_directories(self):
        v2 = self.v2
        stamp = '20261216010101'
        rel = Path('group/product/lot') / stamp
        dst = self.root / 'out'
        board = self.root / 'Image' / rel
        temp = self.root / 'TempInspResult' / rel
        data = self.root / 'ResultData' / stamp
        for folder in (board, temp, data):
            folder.mkdir(parents=True)
        (board/'Total result OK.xml').write_text('<ok/>')
        (temp/'a.txt').write_text('a')
        (data/'b.txt').write_text('b')
        rows = [('0', stamp+'@OK@')]
        done = []
        with patch.object(v2, '_ledger', self.ledger()), patch.object(v2.time, 'sleep'), \
                patch.object(v2, 'wait_io_for_path', wraps=v2.wait_io_for_path) as wait:
            for _ in range(2):
                v2._process_records(rows, done, {}, {}, unittest.mock.Mock(), str(self.root),
                                    str(dst), '', '', (.8, 0, 1, '', 0), None)
            wait.assert_called_once_with(str(board), 1)
            self.assertEqual(done, [(rows[0], True)] * 2)
        for folder in (board, temp, data):
            self.assertFalse(folder.exists())
            self.assertTrue(folder.parent.is_dir())
        self.assertEqual((dst/'Image'/rel/'Total result OK.xml').read_text(), '<ok/>')
        self.assertEqual((dst/'TempInspResult'/rel/'a.txt').read_text(), 'a')
        self.assertEqual((dst/'ResultData'/stamp/'b.txt').read_text(), 'b')

    def test_collection_reuses_original_bytes(self):
        v2 = self.v2
        with patch.object(v2.FS, 'copy2') as copy:
            name = v2.copy_image_with_suffix('missing.jpg', self.root, 'cls', 'OK', raw=b'image')
            self.assertEqual((self.root/name).read_bytes(), b'image')
            copy.assert_not_called()
            (self.root/'missing_cls_OK_1.jpg').write_bytes(b'other')
            next_name = v2.copy_image_with_suffix('missing.jpg', self.root, 'cls', 'OK', raw=b'second')
            self.assertEqual(next_name, 'missing_cls_OK_2.jpg')
            self.assertEqual((self.root/'missing_cls_OK_1.jpg').read_bytes(), b'other')
            self.assertEqual((self.root/next_name).read_bytes(), b'second')

    def test_station_session_options(self):
        opts = self.v2.station_options()
        self.assertEqual((opts.intra_op_num_threads, opts.inter_op_num_threads), (2, 1))
        for group in ('intra', 'inter'):
            self.assertEqual(opts.get_session_config_entry('session.' + group + '_op.allow_spinning'), '0')
