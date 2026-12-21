"""可从 history.csv 重建的 SQLite 索引。仅由后台线程访问。"""
import csv
from datetime import datetime, timedelta
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3
import threading
from contextlib import closing

from history_store import COLUMNS, LEGACY, normalize_row

BOARD_SEGMENT_GAP_SECONDS = 60
ZERO = (0, 0, 0, 0, 0, 0)
_FIELDS = ('task', 'program', 'barcode', 'image', 'defect', 'result', 'details', 'stamp')
_FIELDS_SQL = ','.join(_FIELDS)
_COUNTS = re.compile(r'\bwindows=(\d+) passed=(\d+)$')
_OLD_WINDOW = re.compile(r'\[win([^\]]+)\][^|]*?;res=(OK|NG)')
_LOCK = threading.Lock()
PAGE_SIZE = 500


def window_counts(details, passed):
    # V2 旧文件的同一窗口可能尝试多个算法，只按窗口计一次。
    match = _COUNTS.search(details)
    if match:
        return int(match[1]), int(match[2])
    if '[win' in details:
        windows = {}
        for win, result in _OLD_WINDOW.findall(details):
            windows[win] = windows.get(win, False) or result == 'OK'
        if windows:
            return len(windows), sum(windows.values())
    return 1, int(passed)


def _date(value):
    try:
        return datetime.fromisoformat(value.strip().replace('/', '-'))
    except ValueError:
        return None


def _record(row):
    row = normalize_row(row)
    # 兼容旧版补列把日期放在检测详情的记录。只修正读取结果。
    if not row[7] and len(row[6]) == 19 and _date(row[6]):
        row[6], row[7] = '', row[6]
    dt = _date(row[7])
    return (*row, dt.isoformat(' ') if dt else '')


def summarize(rows, has_time):
    """按条码、时间升序传入。相邻同码记录相差至少 60 秒才分新段。"""
    totals = list(ZERO)
    for _, group in groupby(rows, key=lambda row: row[2]):
        previous = last_stamp = None
        devices = {}
        for row in group:
            stamp = row[8]
            time = previous if stamp == last_stamp else _date(stamp)
            if not devices or (has_time and (not time or not previous or
                    (time - previous).total_seconds() >= BOARD_SEGMENT_GAP_SECONDS)):
                devices.clear()
                board_ok = True
                totals[4] += 1
                totals[5] += 1
            previous, last_stamp = time, stamp
            ok = row[5].strip().upper() == 'OK'
            total, passed = window_counts(row[6], ok)
            totals[0] += total
            totals[1] += passed
            image = row[3].replace('\\', '/').rsplit('/', 1)[-1]
            # 图片名只在当前板段内分组。无图时沿用按行近似。
            key = image or totals[0]
            if key not in devices:
                devices[key] = True
                totals[2] += 1
                totals[3] += 1
            if not ok:
                totals[3] -= devices[key]
                totals[5] -= board_ok
                devices[key] = board_ok = False
    return tuple(totals)


def _signature(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _lines(source, size, encoding):
    # 限定本轮快照的大小。后续追加留到下一轮，兼容 CSV 引号中的换行。
    while source.tell() < size:
        raw = source.readline(size - source.tell())
        if not raw:
            raise OSError('历史文件正在替换，稍后重试')
        yield raw.decode(encoding).lstrip('\ufeff')


def _import(db, source, size, previous, encoding):
    reader = csv.reader(_lines(source, size, encoding), strict=True)
    if not previous:
        header = next(reader, [])
        if '结果' not in header:
            raise ValueError('history.csv 缺少结果列')
        db.execute('DELETE FROM records')
        db.execute('DELETE FROM counts')
    else:
        header = previous['header']
    positions = [header.index(key) if key in header else None for key in COLUMNS]
    for column, aliases in [(3, ('图片', '图片路径', '图像')), (7, ('检测时间', '时间戳', 'Timestamp', 'Time', 'Date', '时间'))]:
        if positions[column] is None:
            positions[column] = next((header.index(key) for key in aliases if key in header), None)
    changed = set()

    def records():
        for row in reader:
            if not row or row == LEGACY or row == COLUMNS:
                continue
            if header not in (LEGACY, COLUMNS):
                if len(row) != len(header):
                    raise ValueError(f'历史文件第 {reader.line_num} 行不完整')
                row = [row[i] if i is not None else '' for i in positions]
            record = _record(row)
            if previous:
                changed.add(record[2])
            yield record

    db.executemany('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)', records())
    return header, changed


def _read_batch(db, path, size, previous):
    with path.open('rb') as source:
        if previous:
            offset = previous['size']
            source.seek(max(0, offset - 256))
            if source.read(min(offset, 256)).hex() != previous['tail']:
                previous = None
                source.seek(0)
        encoding = previous['encoding'] if previous else 'utf-8'
        try:
            header, changed = _import(db, source, size, previous, encoding)
        except UnicodeDecodeError:
            if previous:
                raise
            source.seek(0)
            encoding = 'gbk'
            header, changed = _import(db, source, size, None, encoding)
        source.seek(max(0, size - 256))
        tail = source.read(min(256, size)).hex()
    return previous, changed, dict(size=size, tail=tail, header=header, encoding=encoding)


def _refresh(db, path, sig):
    db.execute('CREATE TABLE IF NOT EXISTS sync_state (id INTEGER PRIMARY KEY, data TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS records (' +
               ','.join(f'{field} TEXT' for field in _FIELDS) + ', ts TEXT)')
    db.execute('CREATE INDEX IF NOT EXISTS by_board ON records(barcode,ts)')
    db.execute('CREATE INDEX IF NOT EXISTS by_time ON records(ts)')
    # 最新任务统计按 trim(task) 精确匹配，并按条码、时间归并。
    db.execute('CREATE INDEX IF NOT EXISTS by_task_board ON records(trim(task),barcode,ts)')
    db.execute('CREATE TABLE IF NOT EXISTS counts (barcode TEXT PRIMARY KEY, '
               'w INTEGER, wp INTEGER, d INTEGER, dp INTEGER, b INTEGER, bp INTEGER)')
    state = db.execute('SELECT data FROM sync_state WHERE id=1').fetchone()
    previous = json.loads(state[0]) if state else None
    if previous and tuple(previous['sig']) == sig:
        return tuple(previous['totals'])
    if previous and (tuple(previous['sig'][:2]) != sig[:2] or previous['size'] >= sig[2]
                     or not previous['tail'].endswith('0a')):
        previous = None
    previous, changed, meta = _read_batch(db, path, sig[2], previous)
    has_time = bool(db.execute("SELECT 1 FROM records WHERE ts > '' LIMIT 1").fetchone())
    select = f'SELECT {_FIELDS_SQL},ts FROM records'
    # 同条码可能补录早于现有记录的复测数据，重算该条码的全部时间段。
    rebuild = not previous or previous['has_time'] != has_time
    if rebuild:
        totals = list(ZERO)
        groups = groupby(db.execute(select + ' ORDER BY barcode,ts'), key=lambda r: r[2])
    else:
        totals = previous['totals']
        groups = ((bc, db.execute(select + ' WHERE barcode=? ORDER BY ts', (bc,))) for bc in changed)
    for bc, rows in groups:
        counts = summarize(rows, has_time)
        old = None
        if not rebuild:
            old = db.execute('SELECT w,wp,d,dp,b,bp FROM counts WHERE barcode=?', (bc,)).fetchone()
        for index, value in enumerate(counts):
            totals[index] += value - (old[index] if old else 0)
        db.execute('INSERT OR REPLACE INTO counts VALUES (?,?,?,?,?,?,?)', (bc, *counts))
    meta.update(sig=sig, totals=totals, has_time=has_time)
    db.execute('INSERT OR REPLACE INTO sync_state VALUES (1,?)', (json.dumps(meta),))
    return tuple(totals)


class History:
    def __init__(self, path='history.csv'):
        self.path = Path(path).resolve()
        self.query_key = None
        self.index = self.path.with_suffix('.sqlite3')

    def signature(self):
        return _signature(self.path)

    def run(self, filters=None):
        """无筛选参数时只返回累计统计。查询在同一快照内取明细与任务令。"""
        with _LOCK:
            sig = self.signature()
            if not sig or not sig[2]:
                return (sig, ZERO) if filters is None else ([], '', ZERO, ZERO, 0)
            with closing(sqlite3.connect(str(self.index))) as db:
                with db:
                    totals = _refresh(db, self.path, sig)
                if filters is None:
                    return sig, totals
                return self._query(db, sig, totals, *filters)

    def _query(self, db, sig, totals, start, end, field, text, page=0):
        if start and end and start > end:
            raise ValueError('开始日期不能晚于结束日期')
        conditions, params = [], []
        if start and end:
            conditions.append('ts >= ? AND ts < ?')
            params.extend([start, (datetime.fromisoformat(end) + timedelta(days=1)).date().isoformat()])
        if text:
            column = _FIELDS[COLUMNS.index(field)]
            conditions.append(f'instr(lower({column}),lower(?))>0')
            params.append(text)
        where = ' WHERE ' + ' AND '.join(conditions) if conditions else ''
        select = f'SELECT {_FIELDS_SQL},ts FROM records'
        key = sig, start, end, field, text
        if self.query_key != key:
            if where:
                count, dated = db.execute(
                    'SELECT count(*),max(ts) FROM records' + where, params).fetchone()
            else:
                # 无筛选时让 SQLite 使用专用 count(*)，避免扫描每行计算两个 max。
                count = db.execute('SELECT count(*) FROM records').fetchone()[0]
                dated = None
            task = db.execute('SELECT task FROM records' + where +
                              ' ORDER BY rowid DESC LIMIT 1', params).fetchone() if count else None
            task = task[0].strip() if task else ''
            if task.casefold() in ('unknown', 'nan'):
                task = ''
            order = ' ORDER BY barcode,ts'
            overall = summarize(db.execute(select + where + order, params), bool(dated)) if where else totals
            current = ZERO
            if task:
                by_task = where + (' AND ' if where else ' WHERE ') + 'trim(task)=?'
                task_params = params + [task]
                n, dated = db.execute('SELECT count(*),max(ts) FROM records' + by_task, task_params).fetchone()
                current = overall if n == count else summarize(
                    db.execute(select + by_task + order, task_params), bool(dated))
            self.summary = task, current, overall, count
            self.query_key = key
        count = self.summary[-1]
        offset = min(page, max(0, (count - 1) // PAGE_SIZE)) * PAGE_SIZE
        rows = db.execute(select + where + ' ORDER BY rowid LIMIT ? OFFSET ?',
                          params + [PAGE_SIZE, offset]).fetchall()
        return (rows, *self.summary)
