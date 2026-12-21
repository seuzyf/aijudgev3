"""验证 Image 维护和 NGBuffer 消费的隔离，以及写回失败后的恢复。"""
import json
import logging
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

        def scan(path):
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
        with patch.object(v2, '_ngbuffer_consumed_cache', {}), \
                patch.object(v2, '_NGBUFFER_CONSUMED_FILE', str(self.root/'consumed.json')):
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
        ledger = self.root / 'consumed.json'
        with patch.object(v2, '_ngbuffer_consumed_cache', {}), \
                patch.object(v2, '_NGBUFFER_CONSUMED_FILE', str(ledger)):
            v2._mark_ngbuffer_consumed([first], self.src)
            self.assertIn('20261216010101:', ledger.read_text())
            v2._ngbuffer_consumed_cache = None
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
        with patch.object(v2, '_ngbuffer_consumed_cache', {old: time.time()}):
            self.assertEqual(v2._pending_inspections([row], self.src, set()), [])
            v2._ngbuffer_consumed_cache[old] -= 8 * 86400
            self.assertEqual(v2._pending_inspections([row], self.src, set()), [row])
