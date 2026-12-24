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

    def test_type6_record_uses_selected_model_and_explains_overlap(self):
        import cv2
        import numpy as np
        import sample_store
        from sample_view import CLS_SCOPE, OBB_SCOPE

        v2 = self.v2
        db = sample_store.connect(self.root / 'review.sqlite3')
        self.addCleanup(db.close)
        cv2.imwrite(str(self.root / '1@1.jpg'), np.zeros((20, 20, 3), np.uint8))
        with patch.object(v2, 'yolo_obb_session', object()), \
                patch.object(v2, '_resolve_inspection_angles', return_value=(0, 90)), \
                patch.object(v2, '_check_obb_angle', return_value=(False, 'angle_ng')) as obb, \
                patch.object(v2, 'cls_score', return_value=(.25, '')) as cls, \
                patch.object(v2, 'publish'), patch.object(v2, 'write_to_history'), \
                patch.object(v2, 'copy_image_with_suffix'), \
                patch.object(v2, 'collect_sample', side_effect=lambda **kw: sample_store.record(db, **kw)):
            for package in ('SOP', 'SOP-SC'):
                self.xml.write_text('<total>' + self.part(1, package, [(1, 6)]) + '</total>')
                v2.process_single_xml(str(self.xml), str(self.root), .8, 1,
                                      '', '', '', str(self.root), str(self.root), self.models)
            obb.assert_called_once()
            cls.assert_called_once()

        sql = """SELECT s.hash,s.model,o.package,o.defect,o.note FROM samples s
                 JOIN observations o ON o.sample=s.id WHERE """
        binary, = db.execute(sql + CLS_SCOPE)
        rotated, = db.execute(sql + OBB_SCOPE)
        self.assertEqual(binary['hash'], rotated['hash'])
        self.assertEqual(tuple(binary)[1:4], ('benchuang_cls_RC.onnx', 'SOP-SC', 'Type6'))
        self.assertIn('采用第3行', binary['note'])
        self.assertIn('未采用 第5行 benchuang_obb.onnx', binary['note'])
        self.assertEqual(tuple(rotated)[1:4], ('benchuang_obb.onnx', 'SOP', 'Type6'))
        self.assertIn('采用第5行', rotated['note'])
        self.assertNotIn('未采用', rotated['note'])

    def test_type0_uses_table_with_non_mount_and_missing_property(self):
        part = self.part(1835, 'SR0402-TA', [(1, 8), (2, 8), (3, 0), (4, 0)])
        part = part.replace('<PackageName>', '<RefID>R714</RefID><PackageName>')
        part = part.replace('<ID>Window3', '<PropertyType>Lead</PropertyType><ID>Window3')
        with self.assertLogs(self.v2.logger, 'DEBUG') as logs:
            self.assertTrue(self.review(part, 4))
        text = '\n'.join(logs.output)
        for window in (3, 4):
            self.assertIn(f'窗口={window} Type0 | 采用第3行', text)
        self.assertIn('实判4窗  通过4窗  未过0窗', text)
        self.assertNotIn('[V2跳过]', text)

    def test_mixed_window_runs_matched_types_without_clearing_unmatched_defects(self):
        for types, expected in [([0, 8], True), ([16, 0, 8], False), ([8, 0, 16], False)]:
            part = self.part(1, 'SR0402-TA', [(1, 0)])
            algorithms = ''.join(f'<AlgorithmData><Type>{t}</Type></AlgorithmData>' for t in types)
            part = part.replace('<AlgorithmData><Type>0</Type></AlgorithmData>', algorithms)
            self.assertEqual(self.review(part, 2), expected)

    def test_type0_mount_and_unloaded_model(self):
        part = self.part(1, 'SR0402-TA', [(3, 0)])
        for tag in ('PartData', 'WindowData'):
            xml = part.replace(f'<{tag}>', f'<{tag}><PropertyType>Mount</PropertyType>')
            self.assertTrue(self.review(xml, 1))
        self.models.refresh.return_value[1].clear()
        with self.assertLogs(self.v2.logger, 'DEBUG') as logs:
            self.assertFalse(self.review(xml, 0))
        self.assertIn('模型未加载', '\n'.join(logs.output))
