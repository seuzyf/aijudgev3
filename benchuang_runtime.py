"""奔创复判进程的本地台账与后台资源监测。"""
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
import threading
from collections import Counter
from contextlib import contextmanager

import psutil

logger = logging.getLogger("aoi." + __name__)


_metrics = Counter()
_lock = threading.Lock()


@contextmanager
def measure(stage):
    start = time.monotonic()
    try:
        yield
    finally:
        elapsed = (time.monotonic() - start) * 1000
        with _lock:
            _metrics[stage + '次数'] += 1
            _metrics[stage + '最长ms'] = max(round(elapsed, 1), _metrics[stage + '最长ms'])


def record_retry():
    with _lock:
        _metrics['NGBuffer重试'] += 1


class BoardLedger:
    """仅由复判工作线程访问。两个历史 JSON 一次性导入，批次恢复仍使用原日志。"""

    def __init__(self, directory):
        root = Path(directory)
        self.db = sqlite3.connect(str(root / 'benchuang_boards.sqlite3'), timeout=3)
        self.next_cleanup = 0
        try:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            with self.db:
                self.db.execute('''CREATE TABLE IF NOT EXISTS records(
                    kind TEXT, identity TEXT, saved REAL NOT NULL,
                    PRIMARY KEY(kind, identity)) WITHOUT ROWID''')
                self.db.execute('CREATE INDEX IF NOT EXISTS expiry ON records(saved)')
                if self.db.execute('PRAGMA user_version').fetchone()[0] == 0:
                    for kind, name in [('ok', 'ok_handled.json'), ('queue', 'ngbuffer_consumed.json')]:
                        try:
                            text = (root / name).read_text(encoding='utf-8-sig').strip()
                            data = json.loads(text) if text else {}
                        except FileNotFoundError:
                            continue
                        self.db.executemany('INSERT OR REPLACE INTO records VALUES(?,?,?)',
                                            ((kind, str(k), float(v)) for k, v in data.items()))
                    self.db.execute('PRAGMA user_version=1')
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def lookup(self, kind, key):
        row = self.db.execute('SELECT saved FROM records WHERE kind=? AND identity=?',
                              (kind, key)).fetchone()
        return row[0] if row else None

    def save(self, kind, keys):
        now = time.time()
        cleanup = now >= self.next_cleanup
        with measure('台账写入'), self.db:
            self.db.executemany('INSERT OR REPLACE INTO records VALUES(?,?,?)',
                                ((kind, key, now) for key in keys))
            if cleanup:
                self.db.execute('DELETE FROM records WHERE saved<=?', (now - 7 * 86400,))
        if cleanup:
            self.next_cleanup = now + 3600


def lower_scan_priority():
    # 只调低当前扫描线程，避免修改整个进程的优先级。
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
        if not kernel.SetThreadPriority(kernel.GetCurrentThread(), -1):
            logging.warning('[性能] 调低扫描线程优先级失败 WinError %d', ctypes.get_last_error())


class ResourceLog:
    def __init__(self):
        self.next_sample = 0
        self.proc = None
        self.last_io = None

    def sample(self):
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now + 60
        try:
            if self.proc is None:
                self.proc = psutil.Process()
                self.proc.cpu_percent()
                self.last_io = self.proc.io_counters()
                return
            proc = self.proc
            io = proc.io_counters()
            handles = proc.num_handles() if os.name == 'nt' else proc.num_fds()
            with _lock:
                metrics = dict(_metrics)
                _metrics.clear()
            logger.debug('[性能] 复判进程 PID=%d CPU=%.1f%% RSS=%.1fMiB 线程=%d 句柄=%d '
                         '本周期读取=%.2fMiB 写入=%.2fMiB 读写次数=%d/%d %s',
                         proc.pid, proc.cpu_percent(), proc.memory_info().rss / 2**20,
                         proc.num_threads(), handles, (io.read_bytes-self.last_io.read_bytes)/2**20,
                         (io.write_bytes-self.last_io.write_bytes)/2**20,
                         io.read_count-self.last_io.read_count, io.write_count-self.last_io.write_count, metrics)
            self.last_io = io
        except (psutil.Error, OSError, AttributeError) as exc:
            logger.debug('[性能] 暂时无法获取进程资源 %s', exc)
