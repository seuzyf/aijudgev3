import tempfile
import unittest
from pathlib import Path

from utils import read_device_settings


class DeviceSettingsTest(unittest.TestCase):
    def test_paths_with_chinese_text_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'config.txt'
            for encoding in ('gbk', 'utf-8', 'utf-8-sig'):
                with self.subTest(encoding=encoding):
                    text = 'Device=神州SMT\nImagePath=中文路径\nokRange=0.835'
                    path.write_text(text, encoding=encoding)
                    self.assertEqual(read_device_settings(path, .9, True), (.835, 0, 1.))
                    self.assertEqual(path.read_text(encoding=encoding),
                                     text + '\ncollect=0\nlag=1.0\n')
                    path.write_text(text + '\ncollect=1\nokRange=0.99\n', encoding=encoding)
                    self.assertEqual(read_device_settings(path, .9), (.99, 1))
