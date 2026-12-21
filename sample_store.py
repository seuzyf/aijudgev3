"""本机多设备样本库。推理记录与人工标注分开存储，采集失败不影响设备回写。"""

import os
import re
import hashlib
import json
import logging
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import time

import cv2
import numpy as np

SETTINGS = Path("workbench.json")
_local = threading.local()
_workers = {}
_lock = threading.Lock()


def settings():
    prefs = dict(root="samples", free=2, limit=0, days=0, unmatched=False, failed=True)
    if SETTINGS.is_file():
        prefs.update(json.loads(SETTINGS.read_text(encoding="utf8")))
    return prefs


def database():
    return Path(settings()["root"]).resolve() / "review.sqlite3"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            stream.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def connect(path=None):
    path = Path(path or database()).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=3)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS images(
            hash TEXT PRIMARY KEY, ext TEXT, size INTEGER, added TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS clusters(
            id INTEGER PRIMARY KEY, category TEXT, feature BLOB, seen INTEGER, representative TEXT);
        CREATE INDEX IF NOT EXISTS categories ON clusters(category, id);
        CREATE TABLE IF NOT EXISTS samples(
            id INTEGER PRIMARY KEY, model TEXT, hash TEXT, reason TEXT,
            prediction TEXT, margin REAL, label TEXT DEFAULT '', hits INTEGER DEFAULT 1,
            category TEXT, feature BLOB, kind TEXT,
            UNIQUE(model, hash));
        CREATE INDEX IF NOT EXISTS references_by_part ON samples(category,label,id);
        CREATE INDEX IF NOT EXISTS queue ON samples(label,model,reason);
        CREATE TABLE IF NOT EXISTS observations(
            id INTEGER PRIMARY KEY, sample INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP,
            device TEXT, job TEXT, board TEXT, folder TEXT, part TEXT, ref TEXT,
            code TEXT, package TEXT, defect TEXT, window TEXT, score REAL, threshold REAL, result TEXT, note TEXT, lot TEXT, version TEXT);
        CREATE INDEX IF NOT EXISTS by_added ON images(added);
        CREATE INDEX IF NOT EXISTS by_hash ON samples(hash);
        CREATE INDEX IF NOT EXISTS by_model ON samples(model,id);
        CREATE INDEX IF NOT EXISTS by_code ON observations(code,sample);
        CREATE INDEX IF NOT EXISTS by_date ON observations(created,sample);
        CREATE TABLE IF NOT EXISTS boxes(hash TEXT PRIMARY KEY, status TEXT, payload TEXT, updated TEXT);
        CREATE TABLE IF NOT EXISTS predictions(hash TEXT, key TEXT, payload TEXT, PRIMARY KEY(hash,key));
        CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, name TEXT, options TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS results(job INTEGER,sample INTEGER, source INTEGER, score REAL, result TEXT, payload TEXT, elapsed REAL, PRIMARY KEY(job,source));
        CREATE INDEX IF NOT EXISTS by_sample ON results(job,sample);
        CREATE TABLE IF NOT EXISTS releases(hash TEXT, dataset TEXT, label TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP,PRIMARY KEY(hash,dataset));
        CREATE TABLE IF NOT EXISTS edits(id INTEGER PRIMARY KEY, sample INTEGER, before TEXT, after TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS processed(event INTEGER PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS totals(key TEXT PRIMARY KEY, value INTEGER);
        INSERT OR IGNORE INTO totals VALUES('bytes',0);
        CREATE TRIGGER IF NOT EXISTS add_bytes AFTER INSERT ON images BEGIN
            UPDATE totals SET value=value+NEW.size WHERE key='bytes'; END;
        CREATE TRIGGER IF NOT EXISTS sub_bytes AFTER DELETE ON images BEGIN
            UPDATE totals SET value=value-OLD.size WHERE key='bytes'; END;
        CREATE INDEX IF NOT EXISTS origins ON observations(sample,id);
    """)
    return db


def _similar(feature, other):
    delta = cv2.absdiff(np.frombuffer(feature, dtype=np.uint8), np.frombuffer(other, dtype=np.uint8))
    return delta.mean() <= 5 and delta.max() <= 36


def comparison(db, category, feature, predicted, threshold, *, confirmed):
    """同器件、同一算法下查找反例。参考标签与 AI 预测分开显示。"""
    opposite = "NG" if predicted == "OK" else "OK"
    if confirmed:
        rows = db.execute(
            """SELECT hash,feature FROM samples WHERE category=? AND label=?
                             ORDER BY id DESC LIMIT 32""",
            (category, opposite),
        )
    else:
        group = json.dumps([category, opposite, threshold])
        rows = db.execute(
            """SELECT representative AS hash,feature FROM clusters WHERE category=?
                             ORDER BY id DESC LIMIT 32""",
            (group,),
        )
    return next((r["hash"] for r in rows if _similar(feature, r["feature"])), None)


def _priority(db, category, feature, predicted, score, threshold, margin, digest):
    if comparison(db, category, feature, predicted, threshold, confirmed=True):
        return "疑似误判"
    if margin <= 0.05 + 1e-10:
        return "临界"
    if 0.4 <= score <= 0.6:
        return "不确定"
    # 同类且同判定时，仅抽查相近图。使用固定代表，避免相似度逐张漂移。
    group = json.dumps([category, predicted, threshold])
    for row in db.execute("SELECT * FROM clusters WHERE category=? ORDER BY id DESC LIMIT 32", (group,)):
        if _similar(feature, row["feature"]):
            db.execute("UPDATE clusters SET seen=seen+1 WHERE id=?", (row["id"],))
            return "抽检" if row["seen"] % 100 == 0 else "相似"
    db.execute(
        "INSERT INTO clusters(category,feature,seen,representative) VALUES(?,?,1,?)", (group, feature, digest)
    )
    if comparison(db, category, feature, predicted, threshold, confirmed=False):
        return "相似异判"
    return "代表"


def annotate(db, ids, label):
    if label not in ("", "OK", "NG", "跳过"):
        raise ValueError("无效标注")
    with db:
        db.executemany(
            "INSERT INTO edits(sample,before,after) SELECT id,label,? FROM samples WHERE id=?",
            [(label, i) for i in ids],
        )
        db.executemany("UPDATE samples SET label=? WHERE id=?", [(label, i) for i in ids])
        if label not in ("OK", "NG"):
            return
        # 新的人工标注也用来找近期已收集的疑似错例。只修改待看优先级。
        for sid in ids:
            ref = db.execute("SELECT category,feature FROM samples WHERE id=?", (sid,)).fetchone()
            candidates = db.execute(
                """SELECT id,feature FROM samples WHERE category=? AND label=''
                AND prediction<>? AND reason NOT IN ('冲突','疑似误判') ORDER BY id DESC LIMIT 128""",
                (ref["category"], label),
            )
            matches = [(r["id"],) for r in candidates if _similar(ref["feature"], r["feature"])]
            db.executemany("UPDATE samples SET reason='疑似误判' WHERE id=?", matches)


def location(db, digest, ext=None, thumb=False):
    base = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("无效图片索引")
    if thumb:
        return base / "thumbnails" / digest[:2] / digest[2:4] / (digest + ".jpg")
    if not ext:
        ext = db.execute("SELECT ext FROM images WHERE hash=?", (digest,)).fetchone()[0]
    if ext not in (".jpg", ".jpeg", ".png", ".bmp"):
        raise ValueError("不支持的图片格式")
    return base / "images" / digest[:2] / digest[2:4] / (digest + ext)


def record(
    db,
    *,
    model,
    score,
    threshold,
    device,
    job,
    board,
    folder,
    part,
    ref,
    code,
    package,
    defect,
    window,
    digest=None,
    image=None,
    raw=None,
    ext=None,
    kind="CLS",
    result=None,
    note="",
    lot="",
    version="",
    smart=True,
    event=None,
):
    if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("无效分数")
    if digest is None:
        digest = hashlib.sha256(raw).hexdigest()
    binary = kind == "CLS" and score is not None
    predicted = ("OK" if score >= threshold else "NG") if binary else (result or "未判")
    margin = abs(score - threshold) if binary else 1.0
    with db:
        if event is not None and not db.execute("INSERT OR IGNORE INTO processed VALUES(?)", (event,)).rowcount:
            return digest
        if not db.execute("SELECT 1 FROM images WHERE hash=?", (digest,)).fetchone():
            path = location(db, digest, ext)
            if raw is not None and not path.exists():
                atomic(path, raw)
            if image is None:
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            scale = min(1, 176 / max(h, w))
            thumb = cv2.resize(
                image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
            )
            ok, data = cv2.imencode(".jpg", thumb)
            if not ok:
                raise ValueError("缩略图编码失败")
            atomic(location(db, digest, thumb=True), data.tobytes())
            db.execute("INSERT INTO images(hash,ext,size) VALUES(?,?,?)", (digest, ext, path.stat().st_size))
        sample = db.execute("SELECT * FROM samples WHERE model=? AND hash=?", (model, digest)).fetchone()
        if sample:
            sid = sample["id"]
            reason = sample["reason"]
            if binary and sample["prediction"] in ("OK", "NG") and sample["prediction"] != predicted:
                reason = "冲突"
            elif reason not in ("冲突", "疑似误判") and margin <= 0.05 + 1e-10:
                reason = "临界"
            elif binary and reason in ("代表", "相似", "抽检", "相似异判") and 0.4 <= score <= 0.6:
                reason = "不确定"
            db.execute(
                "UPDATE samples SET hits=hits+1, reason=?, margin=min(margin,?) WHERE id=?",
                (reason, margin, sid),
            )
        else:
            if image is None:
                image = cv2.imdecode(np.fromfile(location(db, digest), dtype=np.uint8), cv2.IMREAD_COLOR)
            category = json.dumps(
                [device, model, job, code, package, ref if not code else "", defect, image.shape]
            )
            feature = cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA).tobytes()
            reason = (
                _priority(db, category, feature, predicted, score, threshold, margin, digest)
                if binary and smart
                else ("全量" if binary else kind)
            )
            sid = db.execute(
                """INSERT INTO samples(model,hash,reason,prediction,margin,category,feature,kind)
                                VALUES(?,?,?,?,?,?,?,?)""",
                (model, digest, reason, predicted, margin, category, feature, kind),
            ).lastrowid
        db.execute(
            """INSERT INTO observations(sample,device,job,board,folder,part,ref,code,package,
                    defect,window,score,threshold,result,note,lot,version) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                sid,
                device,
                job,
                board,
                folder,
                part,
                ref,
                code,
                package,
                defect,
                window,
                score,
                threshold,
                predicted,
                note,
                lot,
                version,
            ),
        )
    return digest


def export_confirmed(directory, model, errors_only=False):
    """按模型生成独立快照。SQLite 只读事务保证导出期间人工标签一致。"""
    from contextlib import closing

    with closing(connect()) as db:
        db.execute("BEGIN")
        rows = db.execute(
            """SELECT s.*,i.ext FROM samples s JOIN images i USING(hash)
                             WHERE s.model=? AND label IN ('OK','NG')
                             AND (?=0 OR label<>prediction OR reason='冲突') ORDER BY s.id""",
            (model, errors_only),
        )
        root = Path(tempfile.mkdtemp(prefix="AOI_", dir=str(directory)))
        count = 0
        try:
            for label in ("OK", "NG"):
                (root / label).mkdir()
            with (root / "manifest.jsonl").open("w", encoding="utf-8") as stream:
                for row in rows:
                    relative = row["label"] + "/" + row["hash"] + row["ext"]
                    shutil.copyfile(location(db, row["hash"], row["ext"]), root / relative)
                    origins = db.execute("SELECT * FROM observations WHERE sample=? ORDER BY id", (row["id"],))
                    entry = dict(
                        file=relative, model=model, label=row["label"], observations=[dict(o) for o in origins]
                    )
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    count += 1
            if not count:
                raise ValueError("当前模型没有符合导出条件的已确认样本")
            return root, count
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise


def spool(path):
    db = sqlite3.connect(str(path.with_name("spool.sqlite3")), timeout=1)
    db.executescript("""
      PRAGMA journal_mode=WAL;
      CREATE TABLE IF NOT EXISTS pending(id INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT, error TEXT);
      CREATE INDEX IF NOT EXISTS waiting ON pending(error,id);
    """)
    return db


def drain(path):
    """只在线程自己的连接上生成缩略图。进程被停止时未完成的事件可重放。"""
    from contextlib import closing

    with closing(connect(path)) as db, closing(spool(path)) as queue:
        while True:
            jobs = queue.execute(
                "SELECT id,data FROM pending WHERE error IS NULL ORDER BY id LIMIT 32"
            ).fetchall()
            if not jobs:
                return
            for event, payload in jobs:
                try:
                    record(db, event=event, **json.loads(payload))
                    with queue:
                        queue.execute("DELETE FROM pending WHERE id=?", (event,))
                except (ValueError, OSError, cv2.error, AttributeError, TypeError) as exc:
                    with queue:
                        queue.execute("UPDATE pending SET error=? WHERE id=?", (str(exc), event))
                    logging.exception("样本索引失败，保留原图和事件 %s", event)


def start_index(path=None):
    path = path or database()

    def run():
        try:
            while True:
                wake.clear()
                drain(path)
                if wake.wait(2):
                    continue
                with _lock:
                    if not wake.is_set():
                        _workers.pop(path, None)
                        return
        except Exception:
            with _lock:
                _workers.pop(path, None)
            logging.exception("样本索引暂缓，下一次采集或刷新时继续")

    with _lock:
        if path in _workers:
            _workers[path].set()
            return
        wake = _workers[path] = threading.Event()
        threading.Thread(target=run, daemon=True, name="SampleIndex").start()


def policy():
    now = time.monotonic()
    if now >= getattr(_local, "refresh", 0):
        _local.options = settings()
        _local.refresh = now + 3
    return _local.options


def want_extra():
    try:
        return policy()["unmatched"]
    except Exception:
        return False


def collect_sample(raw=None, digest=None, **values):
    """设备接入点。原图与事件先落盘，调用者无需持有图像或等待智能分析。"""
    try:
        opts = policy()
        if values.get("kind") == "失败" and not opts["failed"]:
            return None
        path = Path(opts["root"]).resolve() / "review.sqlite3"
        if getattr(_local, "path", None) != path:
            _local.db = connect(path)
            _local.spool = spool(path)
            _local.path = path
            _local.check_disk = 0
        now = time.monotonic()
        if now < getattr(_local, "retry", 0):
            _local.missed += 1
            return None
        if now >= _local.check_disk:
            if shutil.disk_usage(path.parent).free < opts["free"] * 1024**3:
                raise OSError("低于预留磁盘空间")
            if (
                opts["limit"]
                and _local.db.execute("SELECT value FROM totals WHERE key='bytes'").fetchone()[0]
                >= opts["limit"] * 1024**3
            ):
                raise OSError("达到样本容量上限")
            _local.check_disk = now + 3
        if digest is None:
            digest = hashlib.sha256(raw).hexdigest()
            target = location(_local.db, digest, values["ext"])
            if not target.exists():
                atomic(target, raw)
        values.pop("image", None)
        model = Path("model") / values["model"]
        if model.is_file():
            stat = model.stat()
            values["version"] = f"{stat.st_size}-{stat.st_mtime_ns}"
        with _local.spool:
            _local.spool.execute(
                "INSERT INTO pending(data) VALUES(?)", (json.dumps(dict(values, digest=digest)),)
            )
        start_index(path)
        if getattr(_local, "missed", 0):
            logging.warning("[样本] 恢复采集，暂停期间漏采 %d 条", _local.missed)
            _local.missed = 0
        return digest
    except Exception:
        _local.missed = getattr(_local, "missed", 0) + 1
        _local.retry = time.monotonic() + 30
        logging.exception("[样本] 采集失败，暂停 30 秒，生产继续")
        return None
