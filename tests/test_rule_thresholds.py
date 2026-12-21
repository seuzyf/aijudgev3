import io
from pathlib import Path
import unittest

from openpyxl import Workbook, load_workbook

from benchuang_review import RULE_COLUMNS, SMT_COLUMNS, compile_rules, match_rules


class RuleThresholdTest(unittest.TestCase):
    def test_template_defaults(self):
        for version, columns in ((2, RULE_COLUMNS), (4, SMT_COLUMNS)):
            path = Path(__file__).resolve().parents[1] / f'benchuangV{version}.xlsx'
            book = load_workbook(path)
            rows = book['规则'].values
            self.assertEqual(next(rows), columns)
            for row in rows:
                self.assertEqual(row[-1], .8 if row[-2] else None)
            book.close()
            compile_rules(path.read_bytes(), smt=version == 4)

    def test_v2_limits_and_invalid_thresholds(self):
        book = Workbook()
        sheet = book.active
        sheet.title = '规则'
        sheet.append(RULE_COLUMNS)
        model = 'benchuang_cls_RC.onnx'
        for i, value in enumerate((0, 1, None, -1, 1.1, 'nan', 'bad')):
            sheet.append([None, None, 'SC', f'Type{i}', model, value])
        data = io.BytesIO()
        book.save(data)
        with self.assertLogs(level='WARNING') as logs:
            rules = compile_rules(data.getvalue())
        self.assertEqual(len(logs.output), 5)
        self.assertEqual(match_rules(rules, '', '', 'SC0603'),
                         {'0': (model, 0.), '1': (model, 1.)})

    def test_blacklist_wins_in_both_orders_and_unmatched_has_no_route(self):
        model = 'benchuang_cls_RC.onnx'
        for smt, columns, key in ((False, RULE_COLUMNS, '1'), (True, SMT_COLUMNS, 'blob')):
            allow = ('^C', '^0873', None, key, model, .8)
            for deny in [(None, None, 'SCN', None, model, .8),
                         (None, None, 'SCN', key, None, None)]:
                for rows in ((allow, deny), (deny, allow)):
                    book = Workbook()
                    book.active.title = '规则'
                    book.active.append(columns)
                    for row in rows:
                        book.active.append(row)
                    data = io.BytesIO()
                    book.save(data)
                    rules = compile_rules(data.getvalue(), smt)
                    self.assertEqual(match_rules(rules, 'C19', '087300', 'SCN01'), {})
                    self.assertEqual(match_rules(rules, 'C19', '999', 'SC01'), {})
                    self.assertEqual(match_rules(rules, 'C19', '087300', 'SC01'), {key: (model, .8)})
