import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import review_log


class LogTest(unittest.TestCase):
    def test_bounded_screen_keeps_error_and_recent_lines(self):
        screen = review_log.ScreenLog()
        logger = logging.Logger('test')
        logger.addHandler(screen)
        logger.error('old error')
        for n in range(500):
            logger.info('line %s', n)
        lines, error = screen.drain()
        self.assertIn('old error', error)
        self.assertEqual(len(lines), review_log.VISIBLE_LINES)
        self.assertIn('line 499', lines[-1])
        self.assertFalse(screen.drain()[0])

    def test_rotation_keeps_latest_and_limits_backups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'check.log'
            path.write_bytes(b'ERROR old message\n' + b'a\n'*60000)
            with patch('review_log.LOG_LIMIT', 1024), patch.object(logging.root, 'handlers', []), \
                    patch.object(logging.root, 'level', logging.INFO):
                screen = review_log.configure(path)
                try:
                    self.assertIsNone(screen.drain()[1])
                    for n in range(1000):
                        logging.info('记录 %d', n)
                    logging.info('最后一条')
                    self.assertIn('最后一条', screen.drain()[0][-1])
                finally:
                    for handler in logging.root.handlers:
                        handler.close()
            self.assertIn('最后一条', path.read_text(encoding='gbk'))
            self.assertEqual(len(list(Path(tmp).glob('check.log.*'))), review_log.BACKUPS)
            self.assertLessEqual(max(p.stat().st_size for p in Path(tmp).iterdir()), 1030)
