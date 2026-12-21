"""单向回传。每台设备独立目录，服务器只保存普通文件，不经网络打开 SQLite。"""
from contextlib import closing
from datetime import datetime
import csv
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import socket
import sqlite3
import threading
import uuid

import sample_store as store

CONFIG = Path("station_sync.json")
UNITS = {"分钟": 60, "小时": 3600, "天": 86400}
BATCH = 500
logger = logging.getLogger("aoi.transfer")


def settings():
    cfg = dict(enabled=False, path="", every=1, unit="小时", station=uuid.uuid4().hex[:12])
    try:
        cfg.update(json.loads(CONFIG.read_text(encoding="utf8")))
        validate(cfg)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError):
        logger.exception("数据回传配置异常，已停用")
        cfg = dict(enabled=False, path="", every=1, unit="小时", station=uuid.uuid4().hex[:12])
    return cfg


def validate(cfg):
    if (type(cfg["enabled"]) is not bool or type(cfg["every"]) is not int
            or not 1 <= cfg["every"] <= 999 or cfg["unit"] not in UNITS
            or not re.fullmatch("[a-f0-9]{12}", cfg["station"])):
        raise ValueError("回传频率或工作站标识无效")
    if cfg["enabled"] and not Path(cfg["path"]).is_absolute():
        raise ValueError("请选择服务器共享目录或输入绝对路径")


def save_json(path, obj):
    store.atomic(path, json.dumps(obj, ensure_ascii=False, indent=2).encode("utf8"))


def identity(path):
    stat = path.stat()
    return f"{stat.st_dev}-{stat.st_ino}"


def checkpoint(folder):
    try:
        return json.loads((folder / "_progress.json").read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}


def send_history(src, dest, cancel):
    """按完整 CSV 记录切块，保留检测详情中的引号和换行。"""
    if not src.is_file() or not src.stat().st_size:
        return 0
    state = checkpoint(dest)
    file_id = identity(src)
    limit = src.stat().st_size
    sent = 0
    with src.open("rb") as stream:
        pos = state.get("offset", 0)
        stream.seek(max(0, pos-256))
        if (state.get("file") != file_id or pos > limit
                or stream.read(min(256, pos)).hex() != state.get("tail")):
            state = dict(file=file_id, group=state.get("group", 0)+1, offset=0)
            stream.seek(0)
        if state["offset"] == limit:
            return 0
        if not state["offset"]:
            raw = stream.readline(limit)
            if not raw.endswith(b"\n"):
                return 0
            try:
                raw.decode("utf-8-sig")
                encoding = "utf-8-sig"
            except UnicodeDecodeError:
                encoding = "gbk"
            state.update(header=next(csv.reader([raw.decode(encoding)])), encoding=encoding)

        def lines():
            while stream.tell() < limit:
                line = stream.readline(limit-stream.tell())
                if not line.endswith(b"\n"):
                    return
                yield line.decode(state["encoding"])

        reader = csv.reader(lines(), strict=True)
        while stream.tell() < limit and not cancel.is_set():
            start = stream.tell()
            buf = io.StringIO(newline="")
            writer = csv.writer(buf)
            writer.writerow(state["header"])
            count = 0
            end = start
            for row in reader:
                if row and len(row) != len(state["header"]):
                    raise ValueError(f"历史 CSV 列数异常，偏移 {end}")
                if row:
                    writer.writerow(row)
                count += 1
                end = stream.tell()
                if count >= 5000:
                    break
            if not count:
                break
            if cancel.is_set():
                return sent
            name = f"{state['group']:06d}-{start:016d}.csv"
            store.atomic(dest / name, buf.getvalue().encode("utf-8-sig"))
            stream.seek(max(0, end-256))
            state.update(offset=end, tail=stream.read(min(end, 256)).hex())
            save_json(dest / "_progress.json", state)
            sent += count
    return sent


# observations、edits 为追加记录，boxes 用 INSERT OR REPLACE 生成新 rowid。
# 一个窗口的生产结果与人工标签分开存储，通过 hash、sample 和 source 关联。
STREAMS = {
    "observations": """SELECT o.id AS seq,o.*,s.hash,s.kind,s.model,s.label
        FROM observations o JOIN samples s ON s.id=o.sample""",
    "labels": """SELECT o.id AS seq,o.*,s.hash,s.model FROM edits o JOIN samples s ON s.id=o.sample""",
    "boxes": "SELECT o.rowid AS seq,o.* FROM boxes o",
    "images": "SELECT o.rowid AS seq,o.hash,o.ext,o.size FROM images o",
}


def send_rows(folder, rows):
    data = "".join(json.dumps(dict(r), ensure_ascii=False) + "\n" for r in rows)
    store.atomic(folder / f"{rows[0]['seq']:016d}.jsonl", data.encode("utf8"))


def send_samples(src, root, cancel):
    # 库重建或切换时使用独立序列，避免旧游标跳过新记录。
    key = hashlib.sha256((str(src)+identity(src)).encode()).hexdigest()[:16]
    dest = root / ("samples-" + key)
    state = checkpoint(dest)
    cursor = dest / "_progress.json"
    sent = pictures = 0
    with closing(sqlite3.connect(src.as_uri()+"?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        retries = list(state.get("missing", {}).items())
        for name, sql in STREAMS.items():
            # 有界批次先取完数据释放读锁，再访问共享盘。新写入的行下一轮处理。
            table = {"labels": "edits"}.get(name, name)
            limit = db.execute(f"SELECT max(rowid) FROM {table}").fetchone()[0] or 0
            while state.get(name, 0) < limit and not cancel.is_set():
                rows = db.execute(sql+" WHERE o.rowid>? AND o.rowid<=? ORDER BY o.rowid LIMIT ?",
                                  (state.get(name, 0), limit, BATCH)).fetchall()
                if not rows:
                    break
                if name == "images":
                    for row in rows:
                        if cancel.is_set():
                            return pictures, sent
                        digest, ext = row["hash"], row["ext"]
                        source = store.location(db, digest, ext)
                        target = dest / "images" / digest[:2] / (digest+ext)
                        try:
                            raw = source.read_bytes()
                        except FileNotFoundError:
                            state.setdefault("missing", {})[digest] = ext
                            continue
                        if hashlib.sha256(raw).hexdigest() != digest:
                            state.setdefault("missing", {})[digest] = ext
                            continue
                        store.atomic(target, raw)
                        pictures += 1
                else:
                    send_rows(dest / name, rows)
                    sent += len(rows)
                state[name] = rows[-1]["seq"]
                save_json(cursor, state)
        # 复测任务预先排队，结果由工作台按 source 递增写入。暂停的任务保留独立进度。
        tasks = state.setdefault("tasks", {})
        for job in db.execute("SELECT id FROM jobs WHERE id>?", (state.get("job", 0),)).fetchall():
            tasks[str(job[0])] = 0
            state["job"] = max(state.get("job", 0), job[0])
        for job in list(tasks):
            while not cancel.is_set():
                rows = db.execute("""SELECT r.source AS seq,r.*,j.name,s.hash
                    FROM results r JOIN jobs j ON j.id=r.job JOIN samples s ON s.id=r.sample
                    WHERE r.job=? AND r.source>? ORDER BY r.source LIMIT ?""",
                    (int(job), tasks[job], BATCH)).fetchall()
                if not rows:
                    del tasks[job]
                    save_json(cursor, state)
                    break
                ready = []
                for row in rows:
                    if row["result"] is None:
                        break
                    ready.append(row)
                if not ready:
                    break
                send_rows(dest / "retests" / str(int(job)), ready)
                tasks[job] = ready[-1]["seq"]
                sent += len(ready)
                save_json(cursor, state)
        for digest, ext in retries:
            if cancel.is_set():
                break
            source = store.location(db, digest, ext)
            if source.is_file():
                raw = source.read_bytes()
                if hashlib.sha256(raw).hexdigest() == digest:
                    store.atomic(dest / "images" / digest[:2] / (digest+ext), raw)
                    del state["missing"][digest]
                    pictures += 1
        if retries:
            save_json(cursor, state)
        if state.get("missing"):
            raise OSError(f"有 {len(state['missing'])} 张本机原图缺失或损坏，下轮重试")
    return pictures, sent


def transfer(cfg, cancel):
    validate(cfg)
    if not cfg["enabled"] or cancel.is_set():
        return ""
    dest = Path(cfg["path"]).resolve()
    src = store.database()
    if dest == src.parent or src.parent in dest.parents:
        raise ValueError("回传路径不能放在本机样本库内")
    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())
    folder = dest / ("AOI-" + host + "-" + cfg["station"])
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    history = images = rows = 0
    try:
        history = send_history(Path("history.csv"), folder / "history", cancel)
    except Exception as exc:
        errors.append(f"历史记录 {exc}")
    if src.is_file() and not cancel.is_set():
        try:
            images, rows = send_samples(src, folder, cancel)
        except Exception as exc:
            errors.append(f"样本库 {exc}")
    if errors:
        raise OSError("，".join(errors))
    return f"原图 {images} 张，工作台记录 {rows} 条，复判历史 {history} 条"


class SyncService:
    """主程序持有一个后台线程，保存设置或手动触发可唤醒，不在 GUI 访问网络。"""
    def __init__(self):
        self.cfg = settings()
        self.status = "未启用"
        self.wake = threading.Event()
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.closed = False
        self.worker = None
        self.apply(self.cfg)

    def apply(self, cfg):
        validate(cfg)
        with self.lock:
            self.cancel.set()
            self.cancel = threading.Event()
            self.cfg = dict(cfg)
            self.status = "等待回传" if cfg["enabled"] else "未启用"
            self.wake.set()
            if cfg["enabled"] and self.worker is None:
                self.worker = threading.Thread(target=self.run, name="StationSync", daemon=True)
                self.worker.start()

    def stop(self):
        with self.lock:
            self.closed = True
            self.cancel.set()
            self.wake.set()

    def run(self):
        delay = None
        while True:
            self.wake.wait(delay)
            with self.lock:
                if self.closed:
                    return
                self.wake.clear()
                cfg, cancel = self.cfg, self.cancel
                if not cfg["enabled"]:
                    delay = None
                    continue
                self.status = "正在回传…"
            delay = cfg["every"] * UNITS[cfg["unit"]]
            try:
                status = "完成  " + transfer(cfg, cancel)
                if not cancel.is_set():
                    logger.debug("[数据回传] %s", status)
            except Exception as exc:
                delay = min(delay, 300)
                status = f"失败，{delay//60} 分钟后重试  {exc}"
                logger.exception("[数据回传] %s", status)
            with self.lock:
                if not cancel.is_set():
                    self.status = datetime.now().strftime("%m-%d %H:%M:%S  ") + status
