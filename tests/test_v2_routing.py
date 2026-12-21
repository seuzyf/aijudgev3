import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

from benchuang_review import compile_rules


class V2RoutingTest(unittest.TestCase):
    def setUp(self):
        with patch.object(logging.root, 'handlers', [logging.NullHandler()]), patch('onnxruntime.InferenceSession'):
            import benchuangv2
        self.v2 = benchuangv2
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xml = self.root / 'Total result NG.xml'
        self.models = Mock()
        rules = compile_rules((Path(__file__).resolve().parents[1] / 'benchuangV2.xlsx').read_bytes())
        self.models.refresh.return_value = rules, {'benchuang_cls_RC.onnx': object()}

    def part(self, number, package, windows):
        content = ''.join(f'<WindowData><ID>Window{wid}</ID><ENABLE>true</ENABLE>'
                          f'<AlgorithmData><Type>{algo}</Type></AlgorithmData></WindowData>'
                          for wid, algo in windows)
        return (f'<PartData><ParentId>1</ParentId><ID>{number}</ID>'
                f'<PackageName>{package}</PackageName>{content}</PartData>')

    def review(self, parts, count):
        self.xml.write_text('<total>' + parts + '</total>')
        image = ('1@1.jpg', '1@1.jpg', object())
        with patch.object(self.v2, '_load_part_image', return_value=image), \
                patch.object(self.v2, '_check_cls', return_value=(True, 'test')) as infer, \
                patch.object(self.v2, 'publish'), patch.object(self.v2, 'write_to_history'), \
                patch.object(self.v2, '_write_shopfloor_xml', return_value=('', '')), \
                patch.object(self.v2, 'sync_and_move_board_packages'):
            result = self.v2.process_single_xml(str(self.xml), str(self.root), .8, 0,
                                                '', '', '', str(self.root), str(self.root), self.models)
        self.assertEqual(infer.call_count, count)
        return result

    def test_unmatched_blacklisted_and_ambiguous_do_not_infer_or_rewrite(self):
        for package, windows in [('XYZ', [(1, 1)]), ('SCN', [(1, 1)]), ('SC', [(1, 16)]),
                                 ('SC', [(1, 1), (1, 16)]), ('XYZ', [])]:
            parts = self.part(1, package, windows)
            self.assertFalse(self.review(parts, 0))
            self.assertEqual(self.xml.read_text(), '<total>' + parts + '</total>')

    def test_only_allowed_part_is_removed(self):
        allowed = self.part(1, 'SC', [(1, 1)])
        self.assertTrue(self.review(allowed, 1))
        self.assertFalse(self.review(allowed + self.part(2, 'SCN', [(1, 1)]), 1))
        self.assertEqual([p.findtext('ID') for p in ET.parse(self.xml).findall('PartData')], ['2'])
