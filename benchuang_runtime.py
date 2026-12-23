"""奔创复判进程的本地台账与扫描线程调度。"""
import json
import logging
import os
from pathlib import Path
import sqlite3
import time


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
        with self.db:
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
            logging.warning('[扫描] 调低扫描线程优先级失败 WinError %d', ctypes.get_last_error())
