import csv
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from history_store import write_to_history, LEGACY, COLUMNS
from history_stats import History, ZERO, PAGE_SIZE, window_counts

DATE = '2026-12-16'
ALL = ('', '', '', '')


def row(board='001', image='1@374', result='OK', time='10:00:00', task='001', info=''):
    return [task, 'Program', board, image, 'L_LIFT', result, info, DATE + ' ' + time]


class HistoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        self.history = History()
        self.path = Path('history.csv')

    def write(self, *rows, header=COLUMNS, encoding='utf-8-sig'):
        with self.path.open('w', encoding=encoding, newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    def test_segmentation_59_seconds_merges_60_splits_and_backfill_rejoins(self):
        self.write(row(), row(time='10:00:59'), row(time='10:01:59', result='NG'))
        self.assertEqual(self.history.run()[1], (3, 2, 2, 1, 2, 1))
        with self.path.open('a', newline='') as f:
            csv.writer(f).writerow(row(time='10:01:15'))
        self.assertEqual(self.history.run()[1], (4, 3, 1, 0, 1, 0))
        self.assertEqual(History().run(ALL)[3], (4, 3, 1, 0, 1, 0))

    def test_distinct_boards_same_filename_and_leading_zeros(self):
        self.write(row(), row(board='1', result='NG'))
        self.assertEqual(self.history.run()[1], (2, 1, 2, 1, 2, 1))
        records = self.history.run((DATE, DATE, '单板条码', '001'))[0]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][2], '001')

    def test_v2_window_results_and_legacy_multiple_algorithms(self):
        self.write(row(info='note | windows=3 passed=2', result='NG'))
        self.assertEqual(self.history.run()[1], (3, 2, 1, 0, 1, 0))
        self.assertEqual(window_counts('T1CLS[win7]:note;res=NG | T2CLS[win7]:n;res=OK | '
                                       'T3CLS[win8]:n;res=NG', False), (2, 1))

    def test_same_day_dates_task_and_empty_result(self):
        self.write(row(time='00:00:00'), row(board='2', time='23:59:59', task='002', result='NG'))
        data, task, current, total, count = self.history.run((DATE, DATE, '', ''))
        self.assertEqual((len(data), task, current, total, count),
                         (2, '002', (1, 0, 1, 0, 1, 0), (2, 1, 2, 1, 2, 1), 2))
        self.assertEqual(self.history.run((DATE, DATE, '任务令', 'x')), ([], '', ZERO, ZERO, 0))
        with self.assertRaises(ValueError):
            self.history.run(('2026-12-17', DATE, '', ''))

    def test_migration_and_legacy_writer(self):
        self.write(row()[:6]+[row()[7]], header=LEGACY)
        raw = self.path.read_bytes()
        write_to_history('002', 'prog', '012', '1', 'L_LIFT', 'NG', 'note')
        write_to_history('002', 'prog', '013', '1', 'L_LIFT', 'OK')
        self.assertEqual(next(Path().glob('history.csv.*.bak')).read_bytes(), raw)
        with self.path.open(encoding='utf-8-sig') as f:
            header, first, second, third = list(csv.reader(f))
        self.assertEqual(header, COLUMNS)
        self.assertEqual(first, row())
        self.assertEqual(second[6], 'note')
        self.assertEqual(third[6], '')
        self.assertEqual(len(third), 8)

    def test_failed_migration_does_not_truncate_source(self):
        self.write(row()[:6]+[row()[7]], header=LEGACY)
        original = self.path.read_bytes()
        with patch('history_store.shutil.copy2', side_effect=OSError), self.assertLogs(level=logging.ERROR):
            write_to_history('x', 'p', '2', '1', 'NG', 'NG', 'note')
        self.assertEqual(self.path.read_bytes(), original)

    def test_gbk_misplaced_date_and_csv_quoting(self):
        misplaced = row(image='含,逗号', task='Unknown')
        misplaced[6], misplaced[7] = misplaced[7], ''
        self.write(misplaced, row(info='第一行\n第二行', task='Unknown'), encoding='gbk')
        data, task, current, _, count = self.history.run((DATE, DATE, '', ''))
        self.assertEqual((count, task, current), (2, '', ZERO))
        self.assertEqual(data[0][7], row()[7])
        self.assertEqual(data[1][6], '第一行\n第二行')

    def test_page_and_incremental_cache_after_replacement(self):
        self.write(*(row(board=str(i)) for i in range(PAGE_SIZE+1)))
        data, _, _, total, count = self.history.run((*ALL, 1))
        self.assertEqual((len(data), total[0], count), (1, PAGE_SIZE+1, PAGE_SIZE+1))
        with patch('history_stats._read_batch', side_effect=AssertionError):
            self.assertEqual(self.history.run()[1], total)
        self.write(row(result='NG'))
        self.assertEqual(self.history.run()[1], (1, 0, 1, 0, 1, 0))
        self.history.index.unlink()
        self.assertEqual(History().run()[1], (1, 0, 1, 0, 1, 0))

    def test_incomplete_append_is_retried(self):
        self.write(row())
        self.history.run()
        with self.path.open('ab') as out:
            out.write(b'001,Program,002')
        with self.assertRaises(ValueError):
            self.history.run()
        with self.path.open('ab') as out:
            out.write(b',1@374,L_LIFT,OK,,2026-12-16 10:00:00\r\n')
        self.assertEqual(self.history.run()[1], (2, 2, 2, 2, 2, 2))
