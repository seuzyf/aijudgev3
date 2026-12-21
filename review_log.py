"""单个写盘端，子进程通过独立管道提交日志。"""
from collections import deque
import logging
from logging.handlers import RotatingFileHandler
import multiprocessing
from pathlib import Path
import threading

from utils import get_device_module
import review_preview

LOG_LIMIT = 1024 * 1024
BACKUPS = 5
VISIBLE_LINES = 300
FORMAT = '%(asctime)s - %(levelname)s - %(message)s'


class _GBKFormatter(logging.Formatter):
    def format(self, record):
        # RotatingFileHandler 每次写入前会先格式化一次用于判断是否轮转。
        if not hasattr(record, '_review_disk'):
            record._review_text = super().format(record)
            record._review_disk = record._review_text.encode('gbk', 'replace').decode('gbk')
        return record._review_disk


class ScreenLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.setFormatter(logging.Formatter(FORMAT))
        self.lines = deque(maxlen=VISIBLE_LINES)
        self.error = None

    def emit(self, record):
        text = getattr(record, '_review_text', None) or self.format(record)
        if record.levelno >= logging.ERROR:
            self.error = text
        self.lines.append(text)

    def pop_error(self):
        with self.lock:
            error, self.error = self.error, None
            return error

    def drain(self):
        with self.lock:
            if not self.lines and not self.error:
                return (), None
            lines, self.lines = self.lines, deque(maxlen=VISIBLE_LINES)
            error, self.error = self.error, None
        return lines, error


def configure(path='check.log'):
    # 仅开启本程序的调试日志，避免第三方库刷屏。界面等级不改变写盘端。
    logging.getLogger("aoi").setLevel(logging.DEBUG)
    screen = ScreenLog()
    # 仅回看最后 64 KiB；不再因历史 ERROR 触发弹窗。
    try:
        with Path(path).open('rb') as f:
            start = max(0, f.seek(0, 2) - 65536)
            f.seek(start)
            if start:
                f.readline(65536)
            screen.lines.extend(f.read(65536).decode('gbk', 'replace').splitlines())
    except FileNotFoundError:
        pass
    disk = RotatingFileHandler(path, maxBytes=LOG_LIMIT, backupCount=BACKUPS, encoding='gbk')
    disk.setFormatter(_GBKFormatter(FORMAT))
    logging.basicConfig(level=logging.INFO, handlers=[disk, screen], force=True)
    return screen


class _Sender(logging.Handler):
    def __init__(self, connection):
        super().__init__()
        self.connection = connection
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        try:
            self.connection.send((record.created, record.levelno, self.format(record)))
        except (EOFError, OSError):
            self.handleError(record)


def _receive(connection):
    with connection:
        try:
            while True:
                created, level, message = connection.recv()
                record = logging.LogRecord('review', level, '', 0, message, (), None)
                record.created = created
                record.msecs = int((created % 1) * 1000)
                logging.getLogger().handle(record)
        except (EOFError, OSError):
            return


def _review(connection, device, source, target, preview):
    review_preview.connect(preview)
    with connection:
        config = Path('config.txt')
        verbose = config.exists() and any(line.replace(b' ', b'') == b'debug=1'
                                           for line in config.read_bytes().splitlines())
        logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                            handlers=[_Sender(connection)], force=True)
        try:
            logging.getLogger("aoi").setLevel(logging.DEBUG)
            module = get_device_module(device)
            module.process_all_files(1, source, target)
        except Exception:
            logging.exception("复判进程异常退出，设备=%s", device)
            raise


class ReviewProcess:
    def __init__(self, device, source, target):
        ctx = multiprocessing.get_context('spawn')
        reader, sender = ctx.Pipe(duplex=False)
        self.preview = review_preview.PreviewBuffer(ctx)
        self.process = ctx.Process(target=_review, args=(sender, device, source, target, self.preview))
        self.reader = threading.Thread(target=_receive, args=(reader,), daemon=True)
        try:
            self.process.start()
        except Exception:
            reader.close()
            raise
        finally:
            sender.close()
        self.reader.start()

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
        self.reader.join(timeout=1)
        self.process.close()
