"""工作台任务以 observations.id 固定来源。预测仅写离线结果，绝不覆盖人工标签。"""

import json
import hashlib
import re
import time
from pathlib import Path
import cv2
import numpy as np

from sample_store import location, record
from workbench_models import Runner, branch, parse_line, read_names, signature, OBB_CLASS_NAMES
from benchuang_review import compile_rules, match_rules, OBB_MODEL_NAME, FOREIGN_MODEL_NAME

# 其他设备可注册规则工作簿、编译和路由函数。生产适配器只需提交 collect_sample。
ADAPTERS = {
    "V2": (
        "benchuangV2.xlsx",
        lambda raw: compile_rules(raw),
        lambda rules, o: match_rules(rules, o["ref"], o["code"], o["package"]).get(
            re.sub("^type", "", o["defect"].lower())
        ),
    ),
    "V4": (
        "benchuangV4.xlsx",
        lambda raw: compile_rules(raw, True),
        lambda rules, o: match_rules(rules, o["ref"], o["code"], o["package"]).get(o["defect"].lower()),
    ),
}


def load_image(db, digest):
    image = cv2.imdecode(np.fromfile(location(db, digest), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("图片无法解码")
    return image


def save_boxes(db, digest, status, payload):
    if status not in ("草稿", "已确认", "背景"):
        raise ValueError("无效标注状态")
    if (status == "已确认") != bool(payload["boxes"]) and status != "草稿":
        raise ValueError("请明确标为背景或补齐检测框")
    with db:
        db.execute(
            "INSERT OR REPLACE INTO boxes VALUES(?,?,?,CURRENT_TIMESTAMP)",
            (digest, status, json.dumps(payload)),
        )


def import_dir(db, folder, progress, mode=None):
    model = "本地导入 · " + mode if mode else "本地导入"
    root = Path(folder)
    meta = next((x for x in (root / "data.yaml", root.parent / "data.yaml") if x.is_file()), None)
    names = read_names(meta) if meta and mode != "CLS" else OBB_CLASS_NAMES
    if not meta:
        folders = [
            d.name[7:] for d in root.glob("labels-*") if d.is_dir() and branch(d.name[7:])[1] is not None
        ]
        if folders:
            names = sorted(folders, key=branch)
    errors = []
    count = 0
    for file in root.rglob("*"):
        if file.suffix.lower() not in (".jpg", ".jpeg", ".bmp", ".png") or not file.is_file():
            continue
        if not progress(count, 0, str(file.name)):
            break
        try:
            raw = file.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法解码")
            h, w = image.shape[:2]
            group = file.parent.name
            digest = record(
                db,
                model=model,
                device="导入",
                job=root.name,
                folder=str(file.parent),
                board="",
                part=file.stem,
                ref="",
                code="",
                package="",
                window="",
                defect=group,
                score=None,
                threshold=None,
                kind="导入",
                raw=raw,
                image=image,
                ext=file.suffix.lower(),
                note=str(file),
            )
            if mode != "OBB" and group.upper() in ("OK", "NG"):
                with db:
                    db.execute(
                        "UPDATE samples SET reason=? WHERE hash=? AND model=? AND label=''",
                        ("目录 " + group.upper(), digest, model),
                    )
            label = file.with_suffix(".txt")
            if not label.exists() and group == "images":
                label = file.parent.parent / "labels" / label.name
            if mode != "CLS" and label.is_file() and not db.execute("SELECT 1 FROM boxes WHERE hash=?", (digest,)).fetchone():
                use = list(names)
                boxes = []
                for line in label.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    if group.startswith("labels-"):
                        name = group[7:]
                        if name not in use:
                            use.append(name)
                        line = " ".join([str(use.index(name)), *line.split()[1:]])
                    boxes.append(parse_line(line, use, w, h))
                save_boxes(db, digest, "草稿", dict(boxes=boxes, names=use, shape=[h,w]))
            count += 1
        except Exception as e:
            errors.append(f"{file.name}  {e}")
    return f"导入 {count} 张，异常 {len(errors)} 条  " + "  ".join(errors[:2])


def new_job(db, ids, options):
    with db:
        job = db.execute(
            "INSERT INTO jobs(name,options) VALUES(?,?)", (options["name"], json.dumps(options))
        ).lastrowid
        db.executemany(
            """INSERT OR IGNORE INTO results(job,sample,source)
            SELECT ?,sample,id FROM observations WHERE sample=?""",
            ((job, i) for i in ids),
        )
    return job


def fused(b):
    _, direction = branch(b["name"])
    if direction is None:
        return None
    a = -b["angle"] + (90 if b["w"] < b["h"] else 0)
    axis = a % 180
    diff = lambda x: abs((x - direction + 180) % 360 - 180)
    result = min([axis, axis + 180], key=diff)
    if diff(result) > 45:
        result = (direction + (a - direction + 45) % 90 - 45) % 360
    return result


def run_job(db, job, progress):
    opts = json.loads(db.execute("SELECT options FROM jobs WHERE id=?", (job,)).fetchone()[0])
    kind = opts["kind"]
    total, done = db.execute("SELECT count(*),count(result) FROM results WHERE job=?", (job,)).fetchone()
    runners = {}
    books = {}
    versions = opts.setdefault("versions", {})

    def pin(key, value):
        if versions.get(key, value) != value:
            raise ValueError("模型或规则已变更，请新建任务")
        if key not in versions:
            versions[key] = value
            with db:
                db.execute("UPDATE jobs SET options=? WHERE id=?", (json.dumps(opts), job))

    def route(o):
        if kind != "规则":
            return (
                opts.get("path", ""),
                kind,
                o["threshold"] if opts.get("original") and o["threshold"] is not None else opts.get("threshold", opts.get("confidence")),
            )
        device = o["device"]
        if device not in ADAPTERS:
            return None, "跳过", None
        filename, compile_book, match = ADAPTERS[device]
        if device not in books:
            path = Path(opts.get("book") or filename)
            pin(filename, signature(path))
            books[device] = compile_book(path.read_bytes())
        match_result = match(books[device], o)
        if not match_result:
            return None, "跳过", None
        name, threshold = match_result
        if name == FOREIGN_MODEL_NAME:
            return None, "跳过", None
        task = "OBB" if name == OBB_MODEL_NAME else "CLS"
        if opts.get("workspace", task) != task:
            return None, "跳过", None
        return str(Path("model") / name), task, threshold

    def evaluate(o):
        path, task, threshold = route(o)
        if task == "跳过":
            return None, "跳过", {}
        if task == "仅阈值":
            if o["score"] is None:
                return None, "无分数", {}
            data = {"score": o["score"]}
        else:
            if path not in runners:
                runner = Runner(path, task, opts)
                pin(path, [runner.version, runner.names])
                runners[path] = runner
            runner = runners[path]
            settings = {k: opts.get(k) for k in ("confidence", "size", "iou", "target", "format", "gpu")}
            if kind == "规则" and task == "OBB":
                runner.opts = dict(opts, confidence=threshold)
                settings["confidence"] = threshold
            key = json.dumps(
                [task, runner.version, settings, runner.names if task == "OBB" else None], sort_keys=True
            )

            key = hashlib.sha256(key.encode()).hexdigest()
            cached = db.execute(
                "SELECT payload FROM predictions WHERE hash=? AND key=?", (o["hash"], key)
            ).fetchone()
            if cached and opts.get("reuse", True):
                data = json.loads(cached[0])
            else:
                image = load_image(db, o["hash"])
                data = runner.infer(image)
                if task == "OBB":
                    data["shape"] = list(image.shape[:2])
                with db:
                    db.execute(
                        "INSERT OR REPLACE INTO predictions VALUES(?,?,?)", (o["hash"], key, json.dumps(data))
                    )
            data["model"] = path
            data["version"] = runner.version
        data["threshold"] = threshold
        if task == "OBB":
            if not data["boxes"]:
                return None, "无目标", data
            b = data["boxes"][0]
            data["angle"] = fused(b)
            if kind == "规则":
                match = re.search(r"exp=([\d.-]+).*?tol=([\d.-]+)", o["note"] or "")
                if match and data["angle"] is not None:
                    angle, tol = map(float, match.groups())
                    return None, "OK" if abs((data["angle"] - angle + 180) % 360 - 180) <= tol else "NG", data
            return None, "、".join(data["flags"]) or "待确认", data
        return data["score"], "OK" if data["score"] >= threshold else "NG", data

    last_source = -1
    while done < total:
        rows = db.execute(
            """SELECT o.*,s.hash FROM results r JOIN observations o ON o.id=r.source
            JOIN samples s ON r.sample=s.id WHERE r.job=? AND r.result IS NULL AND r.source>? ORDER BY r.source LIMIT 64""",
            (job, last_source),
        ).fetchall()
        if not rows:
            break
        for o in rows:
            if not progress(done, total, opts["name"]):
                return f"任务 #{job} 已暂停，可继续"
            start = time.monotonic()
            try:
                score, result, data = evaluate(o)
            except Exception as e:
                if not runners or "请新建任务" in str(e):
                    raise
                score, result, data = None, "异常", dict(error=str(e))
            elapsed = (time.monotonic() - start) * 1000
            with db:
                db.execute(
                    "UPDATE results SET result=?,score=?,payload=?,elapsed=? WHERE job=? AND source=?",
                    (result, score, json.dumps(data), elapsed, job, o["id"]),
                )
            last_source = o["id"]
            done += 1
    errors = db.execute("SELECT count(*) FROM results WHERE job=? AND result='异常'", (job,)).fetchone()[0]
    return f"任务 #{job} 完成 {done}/{total}，异常 {errors}"


def prediction(db, sid, job=None):
    row = db.execute(
        """SELECT r.payload,j.options FROM results r JOIN jobs j ON j.id=r.job
        WHERE r.sample=? AND (? IS NULL OR r.job=?) AND r.payload LIKE '%"boxes"%'
        ORDER BY r.job DESC LIMIT 1""",
        (sid, job, job),
    ).fetchone()
    if not row:
        return {}
    data = json.loads(row[0])
    data["names"] = json.loads(row[1])["versions"][data["model"]][1]
    return data


def comparison_rows(db, old, new, scope="1", obb=False):
    truth = "coalesce((SELECT status FROM boxes WHERE hash=s.hash),'待标框')" if obb else "s.label"
    return db.execute(
        f"""SELECT n.sample,{truth} AS label,o.id,o.code,o.ref,o.defect,
        CASE WHEN ?=0 THEN o.result ELSE a.result END previous,n.result,n.score,n.elapsed,n.payload
        FROM results n JOIN observations o ON n.source=o.id JOIN samples s ON n.sample=s.id
        LEFT JOIN results a ON a.job=? AND a.source=n.source
        WHERE ({scope}) AND n.job=? AND n.result IS NOT NULL AND (?=0 OR a.result IS NOT NULL)""",
        (old, old, new, old),
    )


def curve(rows):
    # 仅使用同批有人工真值的二分类分数。按阈值统计漏放、误拦。
    scores = {k: [] for k in ("OK", "NG")}
    for r in rows:
        if r["label"] in scores and r["score"] is not None:
            scores[r["label"]].append(r["score"])
    ok, ng = map(np.sort, scores.values())
    for i in range(101):
        t = i / 100
        missed = len(ng) - int(np.searchsorted(ng, t))
        blocked = int(np.searchsorted(ok, t))
        yield t, len(ok) - blocked + missed, missed, blocked, len(ok), len(ng)
