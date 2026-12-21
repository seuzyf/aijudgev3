"""离线推理和几何。像素坐标，图像 x 向右 y 向下，框角度顺时针，类别方向独立。"""

import ast
import hashlib
import math
import re
from pathlib import Path
import cv2
import numpy as np
import yaml
import onnxruntime as ort

from benchuang_review import cls_score
from workbench_classes import OBB_CLASS_NAMES


def signature(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def classes(value):
    if isinstance(value, dict):
        by_id = {int(i): str(n) for i, n in value.items()}
        value = [by_id[i] for i in range(len(by_id))]
    if not isinstance(value, (list, tuple)) or not value or len(set(value)) != len(value):
        raise ValueError("类别表需要从 0 开始、连续且名称唯一")
    return [str(n) for n in value]


def read_names(path):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    return classes(doc.get("names", doc) if isinstance(doc, dict) else doc)


def branch(name):
    match = re.fullmatch(r"(.+)-(0|90|180|270)", name)
    return (match[1], int(match[2])) if match else (name, None)


def box(name, x, y, w, h, a, conf=1.0):
    if not all(math.isfinite(v) for v in (x, y, w, h, a, conf)) or w <= 0 or h <= 0 or not 0 <= conf <= 1:
        raise ValueError("检测框数值或置信度无效")
    return dict(
        name=name, x=float(x), y=float(y), w=float(w), h=float(h), angle=float(a) % 360, conf=float(conf)
    )


def corners(b):
    a = math.radians(b["angle"])
    c, s = math.cos(a), math.sin(a)
    half = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [b["w"] / 2, b["h"] / 2]
    return half @ np.array([[c, s], [-s, c]]) + [b["x"], b["y"]]


def yolo_line(b, names, width, height):
    pts = corners(b) / [width, height]
    if not np.isfinite(pts).all() or pts.min() < -1e-6 or pts.max() > 1 + 1e-6 or min(b["w"], b["h"]) < 1:
        raise ValueError("框越界或尺寸不足 1 像素，请修正")
    return str(names.index(b["name"])) + " " + " ".join(f"{v:.10f}" for v in pts.clip(0, 1).flat)


def parse_line(line, names, width, height):
    parts = line.strip().split()
    if len(parts) != 9 or not parts[0].isdigit():
        raise ValueError("需要类别 ID 和四对坐标")
    p = np.asarray(parts[1:], float).reshape(4, 2) * [width, height]
    u, v = p[0] - p[1], p[1] - p[2]
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    b = box(names[int(parts[0])], *p.mean(0), w, h, math.degrees(math.atan2(u[1], u[0])))
    yolo_line(b, names, width, height)
    if np.max(np.min(np.linalg.norm(p[:, None] - corners(b), axis=2), axis=1)) > 1:
        raise ValueError("非矩形或顶点顺序异常")
    return b


def rotate_ccw(b, width, names):
    base, d = branch(b["name"])
    if d is None:
        raise ValueError("未提供方向分支，无法增强 " + base)
    target = f"{base}-{(d+90)%360}"
    if target not in names:
        if {n for n in names if branch(n)[0] == base} == {base + "-0", base + "-90"}:
            target = f"{base}-{(d+90)%180}"
        else:
            raise ValueError("缺少旋转方向 " + target)
    return dict(b, x=b["y"], y=width - b["x"], angle=(b["angle"] - 90) % 360, name=target)


def select_boxes(candidates, width, height, mode):
    if not candidates or mode == "全部":
        return candidates

    def rank(b):
        center = (width / 2, height / 2)
        inside = cv2.pointPolygonTest(corners(b).astype("float32"), center, False) >= 0
        distance = (b["x"] - center[0]) ** 2 + (b["y"] - center[1]) ** 2
        if mode == "最高分":
            return -b["conf"]
        if mode == "最近":
            return distance
        return (not inside, -b["conf"] if inside else distance)

    return [min(candidates, key=rank)]


def decode_obb(output, names, minimum, iou, scale, left, top, fmt="自动"):
    rows = np.asarray(output)
    if rows.ndim == 3 and len(rows) == 1:
        rows = rows[0]
    if rows.ndim != 2:
        raise ValueError(f"不支持的 OBB 维度 {rows.shape}")
    dim = len(names) + 5
    if fmt == "自动" and dim == 7 and rows.shape[1] == 7:
        raise ValueError("两类模型的 7 列存在歧义，请指定原始输出或端到端格式")
    post = fmt == "端到端" or (fmt == "自动" and rows.shape[1] == 7 and rows.shape[0] != dim)
    if not post and rows.shape[0] == dim and rows.shape[1] != dim:
        rows = rows.T
    if rows.shape[1] != (7 if post else dim):
        raise ValueError(f"输出 {rows.shape} 与 {len(names)} 个类别不符")
    # Ultralytics end-to-end OBB: cx cy w h confidence class_id radians
    scores = rows[:, 4] if post else rows[:, 4:-1].max(1)
    ids = rows[:, 5] if post else rows[:, 4:-1].argmax(1)
    candidates = []
    for i in np.flatnonzero((scores >= minimum) & (scores > 0)):
        r = rows[i]
        if int(ids[i]) != ids[i] or not 0 <= ids[i] < len(names):
            raise ValueError("检测类别超出映射表，请检查模型和输出格式")
        candidates.append(
            box(
                names[int(ids[i])],
                (r[0] - left) / scale,
                (r[1] - top) / scale,
                r[2] / scale,
                r[3] / scale,
                math.degrees(r[-1]),
                scores[i],
            )
        )
    if not candidates:
        return []
    rects = [((b["x"], b["y"]), (b["w"], b["h"]), b["angle"]) for b in candidates]
    keep = cv2.dnn.NMSBoxesRotated(rects, [b["conf"] for b in candidates], 0.0, float(iou))
    return [candidates[int(i)] for i in np.asarray(keep).flatten()]


class Runner:
    def __init__(self, path, kind, options):
        self.opts = options
        self.path = Path(path)
        self.kind = kind
        self.version = signature(path)
        self.pt = self.path.suffix.lower() == ".pt"
        self.names = None
        if self.pt:
            if kind != "OBB":
                raise ValueError("CLS 请使用 ONNX 模型")
            from ultralytics import YOLO

            self.model = YOLO(str(path), task="obb")
            self.names = classes(self.model.names)
        else:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = options.get("threads", 1)
            opts.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            if options.get("gpu"):
                if "CUDAExecutionProvider" not in ort.get_available_providers():
                    raise ValueError("当前 ONNX Runtime 无 CUDA 支持")
                providers.insert(0, "CUDAExecutionProvider")
            self.model = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            if kind == "CLS":
                return
            metadata = self.model.get_modelmeta().custom_metadata_map
            if metadata.get("names"):
                self.names = classes(ast.literal_eval(metadata["names"]))
        if options.get("yaml"):
            self.names = read_names(options["yaml"])
        elif not self.names:
            for possible in (self.path.with_suffix(".yaml"), self.path.with_name("data.yaml")):
                if possible.is_file():
                    self.names = read_names(possible)
                    break
        if not self.names:
            self.names = OBB_CLASS_NAMES

    def infer(self, image):
        if self.kind == "CLS":
            score, note = cls_score(image, self.model)
            if score is None or not math.isfinite(score):
                raise ValueError(note or "无效输出")
            return dict(score=score)
        h, w = image.shape[:2]
        size = self.opts.get("size", 1024)
        conf = self.opts.get("confidence", 0.5)
        iou = self.opts.get("iou", 0.45)
        if self.pt:
            pred = self.model.predict(
                image,
                imgsz=size,
                conf=conf,
                iou=iou,
                device=0 if self.opts.get("gpu") else "cpu",
                verbose=False,
            )[0]
            candidates = [
                box(self.names[int(cls)], *r[:4], math.degrees(r[4]), score)
                for r, cls, score in zip(
                    pred.obb.xywhr.cpu().tolist(), pred.obb.cls.cpu().tolist(), pred.obb.conf.cpu().tolist()
                )
            ]
        else:
            inp = self.model.get_inputs()[0]
            mh, mw = [d if isinstance(d, int) else size for d in inp.shape[-2:]]
            scale = min(mw / w, mh / h)
            rw, rh = max(1, round(scale * w)), max(1, round(scale * h))
            left, top = (mw - rw) // 2, (mh - rh) // 2
            canvas = np.full((mh, mw, 3), 114, np.uint8)
            canvas[top : top + rh, left : left + rw] = cv2.resize(image, (rw, rh))
            data = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255.0
            out = self.model.run(None, {inp.name: data})[0]
            candidates = decode_obb(
                out, self.names, conf, iou, scale, left, top, self.opts.get("format", "自动")
            )
        boxes = select_boxes(candidates, w, h, self.opts.get("target", "中心优先"))
        flags = []
        if not boxes:
            flags.append("漏检待查")
        if len(candidates) > 1:
            flags.append("多目标")
        for b in boxes:
            if b["conf"] < 0.8:
                flags.append("低置信度")
            if cv2.pointPolygonTest(corners(b).astype("float32"), (w / 2, h / 2), False) < 0:
                flags.append("偏心")
            try:
                yolo_line(b, self.names, w, h)
            except ValueError:
                flags.append("越界")
        return dict(boxes=boxes, candidates=candidates, flags=sorted(set(flags)))
