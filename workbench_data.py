"""独立导出快照，以板号、去重图片和旋转源分组，人工确认后才允许导出。"""

import hashlib
import json
import re
from pathlib import Path
import shutil
import tempfile
import cv2
import yaml
from sample_store import location
from workbench_models import branch, rotate_ccw, yolo_line
from workbench_tasks import load_image


def safe(value):
    if not re.fullmatch(r"[\w. -]+", value) or value.endswith((" ", ".")) or ".." in value:
        raise ValueError("非法类别名 " + value)
    return value


def split_groups(db, selected):
    parent = {}

    def find(key):
        while key in parent:
            if parent[key] in parent:
                parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    groups = {}
    for row in selected:
        digest = row["hash"]
        for o in db.execute(
            """SELECT device,board,folder,part FROM observations
            JOIN samples s ON s.id=sample WHERE s.hash=?""",
            (digest,),
        ):
            if o["device"] == "导入":
                key = "image:" + re.sub("_(cw|ccw|rot)_?(90|180|270|0)$", "", o["part"], flags=re.I)
            elif o["board"] and o["board"] != "Unknown":
                key = "board:" + o["board"]
            else:
                key = "folder:" + o["device"] + "/" + o["folder"]
            a, b = find(key), find(digest)
            if a != b:
                parent[max(a, b)] = min(a, b)
        groups[digest] = digest
    return {d: int(hashlib.sha256(find(d).encode()).hexdigest(), 16) % 100 for d in groups}


def dataset(db, ids, folder, options, progress):
    kind = options["kind"]
    selected = {}
    names = None
    for sid in ids:
        row = db.execute(
            """SELECT s.*,i.ext,b.payload,b.status FROM samples s JOIN images i USING(hash)
            LEFT JOIN boxes b USING(hash) WHERE s.id=?""",
            (sid,),
        ).fetchone()
        h = row["hash"]
        if (
            options.get("new")
            and db.execute("SELECT 1 FROM releases WHERE hash=? AND label LIKE ?", (h, kind + "/%")).fetchone()
        ):
            continue
        if kind == "CLS":
            if row["label"] not in ("OK", "NG"):
                continue
            if options.get("errors") and (
                row["kind"] != "CLS" or (row["prediction"] == row["label"] and row["reason"] != "冲突")
            ):
                continue
            if h in selected and selected[h]["label"] != row["label"]:
                raise ValueError("同图标注冲突 " + h)
        else:
            if row["status"] not in ("已确认", "背景"):
                continue
            if row["status"] == "已确认":
                mapping = json.loads(row["payload"])["names"]
                if names is not None and names != mapping:
                    raise ValueError("所选标注的类别映射不同，请分开导出")
                names = mapping
        selected[h] = row
    if not selected:
        raise ValueError("没有符合条件的人工确认样本")
    if options.get("balance") and kind == "CLS":
        limit = min(sum(r["label"] == v for r in selected.values()) for v in ("OK", "NG"))
        if limit == 0:
            raise ValueError("平衡导出需要同时提供 OK 和 NG")
        selected = {
            h: selected[h]
            for v in ("OK", "NG")
            for h in sorted(k for k, r in selected.items() if r["label"] == v)[:limit]
        }
    if kind != "CLS" and not names:
        raise ValueError("需要至少一张已确认的正样本")
    if kind == "专用":
        # 保留完整方向词表，避免导出子集时类别下标重排。
        for name in names:
            if branch(name)[1] is None:
                raise ValueError("训练脚本要求名称末尾带方向 " + name)
            safe(name)
        names = sorted(names, key=branch)
    groups = split_groups(db, selected.values())
    root = Path(tempfile.mkdtemp(prefix="AOI_", dir=str(folder)))
    releases = []
    stats = {}
    try:
        if kind == "专用":
            for name in names:
                (root / "input" / ("labels-" + name)).mkdir(parents=True)
        if kind == "YOLO":
            for split in ("train", "val", "test"):
                for sub in ("images", "labels"):
                    (root / split / sub).mkdir(parents=True)
        if names:
            doc = dict(path=root.resolve().as_posix(), names=dict(enumerate(names)), nc=len(names))
            if kind == "YOLO":
                doc.update(train="train/images", val="val/images", test="test/images")
            (root / "data.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf8")
        with (root / "manifest.jsonl").open("w", encoding="utf8") as manifest:
            for count, (digest, row) in enumerate(selected.items()):
                if not progress(count, len(selected), "生成数据集"):
                    raise ValueError("已取消导出")
                n = groups[digest]
                split = (
                    "train"
                    if n < options["train"]
                    else ("val" if n < options["train"] + options["val"] else "test")
                )
                original = location(db, digest, row["ext"])
                paths = []
                if kind == "CLS":
                    tag = row["label"]
                    target = root / split / tag / (digest + row["ext"])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, target)
                    paths.append(target)
                else:
                    tag = row["status"]
                    boxes = json.loads(row["payload"])["boxes"]
                    image = load_image(db, digest)
                    for step in range(4 if options.get("rotate") and boxes else 1):
                        h, w = image.shape[:2]
                        stem = digest + (f"_ccw{90*step}" if step else "")
                        if kind == "专用":
                            if len(set(b["name"] for b in boxes)) > 1:
                                raise ValueError("同图含多种类别，请用标准 YOLO 导出")
                            images = labels = root / "input" / ("labels-" + boxes[0]["name"] if boxes else "bg")
                        else:
                            images, labels = root / split / "images", root / split / "labels"
                        images.mkdir(parents=True, exist_ok=True)
                        target = images / (stem + (".png" if step else row["ext"]))
                        if step:
                            ok, raw = cv2.imencode(".png", image)
                            if not ok:
                                raise ValueError("旋转图片写入失败")
                            target.write_bytes(raw.tobytes())
                        else:
                            shutil.copyfile(original, target)
                        if boxes or kind == "YOLO":
                            lines = [yolo_line(b, names, w, h) + "\n" for b in boxes]
                            (labels / (stem + ".txt")).write_text("".join(lines), encoding="utf8")
                        paths.append(target)
                        if options.get("rotate") and boxes and step < 3:
                            boxes = [rotate_ccw(b, w, names) for b in boxes]
                            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                stats[(split if kind != "专用" else "input") + "/" + tag] = stats.get(
                    (split if kind != "专用" else "input") + "/" + tag, 0
                ) + len(paths)
                origins = [
                    dict(o) for o in db.execute("SELECT * FROM observations WHERE sample=?", (row["id"],))
                ]
                manifest.write(
                    json.dumps(
                        dict(
                            hash=digest,
                            model=row["model"],
                            label=tag,
                            files=[x.relative_to(root).as_posix() for x in paths],
                            observations=origins,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                releases.append((digest, str(root), kind + "/" + tag))
        (root / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
        with db:
            db.executemany("INSERT INTO releases VALUES(?,?,?,CURRENT_TIMESTAMP)", releases)
        return f"已导出 {len(selected)} 张原图，含增强共 {sum(stats.values())} 张。目录 {root}"
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
