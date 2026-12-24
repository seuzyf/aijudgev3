from review_preview import publish
from sample_store import collect_sample, want_extra
from history_store import write_to_history
import csv
from functools import lru_cache
import io
import logging
logger = logging.getLogger("aoi." + __name__)
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import onnxruntime as ort

from benchuang_review import (
    FOREIGN_MODEL_NAME, OBB_MODEL_NAME, ReviewModels, Stage, cls_score, decide_cls,
    log_heartbeat, match_rules,
)

RULES_PATH = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().with_name("benchuangV4.xlsx")
POLL_SECONDS = 0.5
HEARTBEAT_SECONDS = 10

# ✅ 兼容 Python 3.8 的日志配置（避免 force=True 或多行格式语法报错）
root_logger = logging.getLogger()
if not root_logger.handlers:
    file_handler = logging.FileHandler("check.log", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.setLevel(logging.DEBUG)

# ================= OBB 模型 226 类（与训练 data.yaml 顺序一致） =================
OBB_CLASS_NAMES = [
    "0226A-01-0", "0226A-01-90", "0226A-01-180", "0226A-01-270",
    "0226A-02-0", "0226A-02-90", "0226A-02-180", "0226A-02-270",
    "0226A-03-0", "0226A-03-90", "0226A-03-180", "0226A-03-270",
    "0302-01-0", "0302-01-90", "0302-01-180", "0302-01-270",
    "0812-0", "0812-90", "0812-180", "0812-270",
    "0903-01-0", "0903-01-90", "0903-01-180", "0903-01-270",
    "0904-0", "0904-90", "0904-180", "0904-270",
    "1304-0", "1304-90", "1304-180", "1304-270",
    "1304B01-0", "1304B01-90", "1304B01-180", "1304B01-270",
    "1304B02-0", "1304B02-90", "1304B02-180", "1304B02-270",
    "1304B03-0", "1304B03-90",
    "1419-01-0", "1419-01-90",
    "1502A01-0", "1502A01-90", "1502A01-180", "1502A01-270",
    "1502A02-0", "1502A02-90", "1502A02-180", "1502A02-270",
    "1502A03-0", "1502A03-90", "1502A03-180", "1502A03-270",
    "1508B01-0", "1508B01-90", "1508B01-180", "1508B01-270",
    "1703-01-0", "1703-01-90", "1703-01-180", "1703-01-270",
    "1904-0", "1904-90",
    "4704-0", "4704-90", "4704-180", "4704-270",
    "4704-02-0", "4704-02-90", "4704-02-180", "4704-02-270",
    "4704-03-0", "4704-03-90", "4704-03-180", "4704-03-270",
    "4704-04-0", "4704-04-90", "4704-04-180", "4704-04-270",
    "4704-05-0", "4704-05-90", "4704-05-180", "4704-05-270",
    "4799-0", "4799-90", "4799-180", "4799-270",
    "MLF6-01-0", "MLF6-01-90", "MLF6-01-180", "MLF6-01-270",
    "OSC-0", "OSC-90", "OSC-180", "OSC-270",
    "OSC-01-0", "OSC-01-90", "OSC-01-180", "OSC-01-270",
    "PAMCB-0", "PAMCB-90", "PAMCB-180", "PAMCB-270",
    "QFN20-01-0", "QFN20-01-90", "QFN20-01-180", "QFN20-01-270",
    "QFN32-01-0", "QFN32-01-90", "QFN32-01-180", "QFN32-01-270",
    "SBD-0", "SBD-90", "SBD-180", "SBD-270",
    "SC0204-0", "SC0204-90",
    "SC0402-0", "SC0402-90",
    "SC0603-0", "SC0603-90",
    "SC0805-01-0", "SC0805-01-90",
    "SC1206-0", "SC1206-90",
    "SC1210-0", "SC1210-90",
    "SD-01-0", "SD-01-90", "SD-01-180", "SD-01-270",
    "SD1714A-0", "SD1714A-90", "SD1714A-180", "SD1714A-270",
    "SL3-01-0", "SL3-01-90", "SL3-01-180", "SL3-01-270",
    "SOD123-0", "SOD123-90", "SOD123-180", "SOD123-270",
    "SOD523-0", "SOD523-90", "SOD523-180", "SOD523-270",
    "SOD882-0", "SOD882-90", "SOD882-180", "SOD882-270",
    "SON8-01-0", "SON8-01-90", "SON8-01-180", "SON8-01-270",
    "SOP16-01-0", "SOP16-01-90", "SOP16-01-180", "SOP16-01-270",
    "SOP4-01-0", "SOP4-01-90", "SOP4-01-180", "SOP4-01-270",
    "SOP8-01-0", "SOP8-01-90", "SOP8-01-180", "SOP8-01-270",
    "SOP8A01-0", "SOP8A01-90", "SOP8A01-180", "SOP8A01-270",
    "SOT223A-0", "SOT223A-90", "SOT223A-180", "SOT223A-270",
    "SOT23-0", "SOT23-90", "SOT23-180", "SOT23-270",
    "SOT23-5-0", "SOT23-5-90", "SOT23-5-180", "SOT23-5-270",
    "SOT89A-0", "SOT89A-90", "SOT89A-180", "SOT89A-270",
    "SPL0707-0", "SPL0707-90",
    "SPL0707-01-0", "SPL0707-01-90",
    "SPL0707-02-0", "SPL0707-02-90",
    "SPL0808-0", "SPL0808-90", "SPL0808-180", "SPL0808-270",
    "SPL0808-01-0", "SPL0808-01-90",
    "SPL1107-01-0", "SPL1107-01-90", "SPL1107-01-180", "SPL1107-01-270",
    "SPL3-01-0", "SPL3-01-90", "SPL3-01-180", "SPL3-01-270",
    "SPL3-02-0", "SPL3-02-90", "SPL3-02-180", "SPL3-02-270",
    "SR0402-0", "SR0402-90",
    "SR0603-0", "SR0603-90",
    "SR0805-0", "SR0805-90",
    "SRLY8-01-0", "SRLY8-01-90", "SRLY8-01-180", "SRLY8-01-270",
    "TBC-0", "TBC-90",
]
assert len(OBB_CLASS_NAMES) == 226, f"OBB 类别数应为 226，实际 {len(OBB_CLASS_NAMES)}"

DEFAULT_ANGLE_TOL = 20.0

CAD_TO_IMAGE_ANGLE = {
    0.0: 0, 45.0: 0, -315.0: 0, 60.0: 0, -300.0: 0, 300.0: 0, -60.0: 0,
    90.0: 270, -270.0: 270, 135.0: 270, -225.0: 270, 150.0: 270, -210.0: 270,
    30.0: 270, -150.0: 270,
    180.0: 180, -180.0: 180, 225.0: 180, -135.0: 180, 240.0: 180, -120.0: 180,
    120.0: 180, -240.0: 180,
    270.0: 90, -90.0: 90, 315.0: 90, -45.0: 90, 330.0: 90, -30.0: 90,
    210.0: 90, -330.0: 90,
}

# ================= 模型加载 =================
providers = ["CPUExecutionProvider"]
yolo_obb_session = None

try:
    yolo_obb_session = ort.InferenceSession(
        "./model/benchuang_obb.onnx", providers=providers
    )
    logger.info("载入模型：奔创OBB检测模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"OBB模型加载失败: {e}")


@lru_cache(maxsize=1)
def _foreign_model():
    # 原来的固定异物模型不参与二分类模型热更新。未使用异物规则时不依赖 YOLO。
    try:
        from ultralytics import YOLO
        model = YOLO("./model/feiliao.pt")
        model.eval()
        logger.info("载入异物检测模型 feiliao.pt 成功")
        return model
    except Exception:
        logging.exception("异物检测模型加载失败，相关窗口保留 AING")
        return None


# ================= OBB / CLS 推理辅助 =================
def _angular_diff(a, b):
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def _split_cls_name(cls_name):
    parts = cls_name.rsplit("-", 1)
    if len(parts) == 2:
        try:
            return parts[0], int(parts[1])
        except ValueError:
            pass
    return cls_name, None


def _map_cad_to_image_angle(deg):
    if deg is None:
        return None
    try:
        d = float(deg)
    except (ValueError, TypeError):
        return None
    if d in CAD_TO_IMAGE_ANGLE:
        return CAD_TO_IMAGE_ANGLE[d]
    dn = d % 360.0
    if dn in CAD_TO_IMAGE_ANGLE:
        return CAD_TO_IMAGE_ANGLE[dn]
    if (dn - 360.0) in CAD_TO_IMAGE_ANGLE:
        return CAD_TO_IMAGE_ANGLE[dn - 360.0]
    return int(round(dn / 90.0)) * 90 % 360


def _letterbox_predict_obb(img_bgr, conf_thres):
    """OBB 推理；conf_thres 取规则表中该模型的最低阈值"""
    if yolo_obb_session is None:
        return None, "obb_model_not_loaded"
    if img_bgr is None:
        return None, "obb_no_image"
    try:
        h_img, w_img = img_bgr.shape[:2]
        in_shape = yolo_obb_session.get_inputs()[0].shape
        model_h = in_shape[2] if isinstance(in_shape[2], int) else 1024
        model_w = in_shape[3] if isinstance(in_shape[3], int) else 1024

        scale = min(model_w / w_img, model_h / h_img)
        new_w = int(round(w_img * scale))
        new_h = int(round(h_img * scale))
        resized = cv2.resize(
            img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        dw = (model_w - new_w) / 2
        dh = (model_h - new_h) / 2
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        blob = padded[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0)

        preds = yolo_obb_session.run(
            None, {yolo_obb_session.get_inputs()[0].name: blob}
        )[0]

        if preds.ndim == 3:
            preds = preds[0]
        feat_dim = 4 + len(OBB_CLASS_NAMES) + 1
        if preds.shape[0] == feat_dim:
            preds = preds.T
        elif preds.shape[1] != feat_dim:
            return None, f"obb_bad_shape{preds.shape}"

        cx_all = preds[:, 0]
        cy_all = preds[:, 1]
        w_all = preds[:, 2]
        h_all = preds[:, 3]
        cls_scores = preds[:, 4 : 4 + len(OBB_CLASS_NAMES)]
        angle_all = preds[:, 4 + len(OBB_CLASS_NAMES)]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= float(conf_thres)
        if not np.any(mask):
            return None, f"low_conf(max={float(confs.max()):.3f})"

        idxs = np.where(mask)[0]
        best_i = int(idxs[np.argmax(confs[idxs])])

        orig_x = (float(cx_all[best_i]) - left) / scale
        orig_y = (float(cy_all[best_i]) - top) / scale
        orig_w = float(w_all[best_i]) / scale
        orig_h = float(h_all[best_i]) / scale
        angle_rad = float(angle_all[best_i])
        cls_id = int(cls_ids[best_i])
        conf = float(confs[best_i])
        cls_name = (
            OBB_CLASS_NAMES[cls_id]
            if 0 <= cls_id < len(OBB_CLASS_NAMES)
            else "UNK"
        )

        return (
            {
                "cls_id": cls_id,
                "cls_name": cls_name,
                "conf": conf,
                "cx": orig_x,
                "cy": orig_y,
                "w": orig_w,
                "h": orig_h,
                "xywhr": [orig_x, orig_y, orig_w, orig_h, angle_rad],
                "angle_rad": angle_rad,
            },
            f"cls={cls_name},conf={conf:.3f}",
        )
    except Exception as e:
        logging.error(f"OBB 推理异常: {e}", exc_info=True)
        return None, "obb_exception"


def _fuse_obb_angle(xywhr, cls_id):
    """OBB 回归角(CW) + 类别方向分支 → 最终精确角度(0~360, CCW)"""
    cx, cy, w, h, angle_rad = [float(v) for v in xywhr]
    cls_name = (
        OBB_CLASS_NAMES[int(cls_id)]
        if 0 <= int(cls_id) < len(OBB_CLASS_NAMES)
        else "UNK"
    )
    _, dir_deg = _split_cls_name(cls_name)
    if dir_deg is None:
        return None, None

    obb_deg = -math.degrees(angle_rad)
    obb_long_deg = obb_deg + 90.0 if w < h else obb_deg
    obb_axis_180 = obb_long_deg % 180.0

    cand_1 = obb_axis_180
    cand_2 = (obb_axis_180 + 180.0) % 360.0
    if _angular_diff(cand_1, dir_deg) <= _angular_diff(cand_2, dir_deg):
        final_angle = cand_1
    else:
        final_angle = cand_2

    if _angular_diff(final_angle, dir_deg) > 45.0:
        offset = ((obb_long_deg - dir_deg + 45.0) % 90.0) - 45.0
        final_angle = (dir_deg + offset) % 360.0

    return final_angle % 360.0, int(dir_deg) % 360


def _decide_obb(det, info, expected_img_angle, threshold, tol_deg=DEFAULT_ANGLE_TOL):
    if det is None:
        return False, f"no_det({info})"
    if det["conf"] < threshold:
        return False, f"low_conf({info})"
    fused, dir_branch = _fuse_obb_angle(det["xywhr"], det["cls_id"])
    if fused is None:
        return False, f"no_dir_branch({info})"
    diff = _angular_diff(fused, expected_img_angle)
    if diff <= float(tol_deg):
        return (
            True,
            f"angle_ok(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})",
        )
    return (
        False,
        f"angle_ng(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})",
    )


def _foreign_score(image, threshold):
    model = _foreign_model()
    if model is None:
        return None, "foreign_model_not_loaded"
    cy, cx = image.shape[0] / 2.0, image.shape[1] / 2.0
    strongest, label = -1., None
    for result in model.predict(image, conf=threshold, verbose=False):
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0].item())
            if class_id != 2 and x1 <= cx <= x2 and y1 <= cy <= y2:
                confidence = float(box.conf[0].item())
                if confidence > strongest:
                    strongest, label = confidence, class_id
    return strongest, f"foreign_ng(cls={label})"


def read_threshold_from_config(config_path="config.txt"):
    default_okrange = 0.5
    default_collect = 0
    default_lag = 1.0
    default_max = 0

    okrange_found = False
    collect_found = False
    lag_found = False
    max_found = False

    okrange_value = default_okrange
    collect_value = default_collect
    lag_value = default_lag
    max_value = default_max

    try:
        if not os.path.exists(config_path):
            with open(config_path, "w", encoding="utf-8-sig") as f:
                f.write(f"okRange={default_okrange}\n")
                f.write(f"collect={default_collect}\n")
                f.write(f"lag={default_lag}\n")
                f.write(f"max={default_max}\n")
            return default_okrange, default_collect, default_lag, default_max

        encoding_used = "utf-8-sig"
        try:
            with open(config_path, "r", encoding="utf-8-sig") as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            encoding_used = "gbk"
            with open(config_path, "r", encoding="gbk") as f:
                lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if key == "okRange":
                # 保留旧配置字段，复判只使用表格阈值。
                okrange_found = True
            elif key == "collect":
                collect_value = int(val)
                collect_found = True
            elif key == "lag":
                lag_value = float(val)
                lag_found = True
            elif key == "max":
                try:
                    max_value = int(val)
                except ValueError:
                    max_value = default_max
                max_found = True

        append_lines = []
        if not okrange_found:
            append_lines.append(f"okRange={default_okrange}\n")
        if not collect_found:
            append_lines.append(f"collect={default_collect}\n")
        if not lag_found:
            append_lines.append(f"lag={default_lag}\n")
        if not max_found:
            append_lines.append(f"max={default_max}\n")

        if append_lines:
            need_newline = bool(lines) and not lines[-1].endswith("\n")
            with open(config_path, "a", encoding=encoding_used) as f:
                if need_newline:
                    f.write("\n")
                for item in append_lines:
                    f.write(item)

        return okrange_value, collect_value, lag_value, max_value
    except Exception as e:
        logging.error(f"配置读取失败: {e}")
        return default_okrange, default_collect, default_lag, default_max


def copy_image_with_suffix(src_path, dest_folder, ngtype, result):
    base_name, ext = os.path.splitext(os.path.basename(src_path))
    ngtype_safe = str(ngtype).replace("/", "_").replace("\\", "_")
    result = str(result).replace("/", "_").replace("\\", "_")
    base_filename = f"{base_name}_{ngtype_safe}_{result}{ext}"
    dest_path = os.path.join(dest_folder, base_filename)
    counter = 1
    while os.path.exists(dest_path):
        new_filename = f"{base_name}_{ngtype_safe}_{result}_{counter}{ext}"
        dest_path = os.path.join(dest_folder, new_filename)
        counter += 1
    try:
        shutil.copy(src_path, dest_path)
        logger.debug(f"图片已复制到 {dest_path}")
    except Exception as e:
        logging.error(f"归档图片复制失败: {e}")


def _read_csv(path):
    """按文本读取，保留前导零、空单元格、条码和原始列顺序。"""
    data = path.read_bytes()
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = data.decode("gbk")
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    header = next(reader, [])
    columns = [name.strip().upper() for name in header]
    missing = {"ARRAY", "PARTID", "NG_NAME", "FLAG"} - set(columns)
    if missing or len(set(columns)) != len(columns):
        raise ValueError(f"CSV 表头缺列或重复，缺少 {sorted(missing)}")
    rows = []
    for values in reader:
        if not values:
            continue
        if len(values) != len(columns):
            raise ValueError(f"第 {reader.line_num} 行列数不符，可能仍在写入")
        rows.append(dict(zip(columns, values)))
    return data, header, rows


def _write_result(target, content):
    # 避免维修站在写入过程中读到半份 CSV。
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp")
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        os.replace(temp_path, target)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _archive_csv(source, original, header, rows, history, output):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(row.values() for row in rows)
    content = buf.getvalue().encode("utf-8-sig")
    if source.read_bytes() != original:
        raise ValueError("复判期间 CSV 有更新，保留源文件，下轮重读")
    _write_result(history / source.name, content)
    _write_result(output / source.name, content)
    if source.read_bytes() != original:
        raise ValueError("归档期间 CSV 有更新，保留源文件，下轮重读")
    source.unlink()


def _xml_folder(root, board):
    # 只在需要 XML 时查找，每板最多扫描一次。
    if not root.is_dir():
        return None
    direct = root / board
    if direct.is_dir():
        return direct
    with os.scandir(root) as entries:
        groups = sorted((e.name for e in entries if e.is_dir()), reverse=True)
    for group in groups:
        candidate = root / group / board
        if candidate.is_dir():
            return candidate
    return None


def _part_xml(folder, stem, required):
    """器件 XML 由 ARRAY@PARTID 定位，与图片后缀无关。"""
    for attempt in range(3 if required else 1):
        path = folder / (stem + ".xml")
        try:
            root = ET.parse(path).getroot()
            break
        except (OSError, ET.ParseError, ValueError, LookupError) as exc:
            if not required:
                return None
            if attempt == 2:
                logging.warning("[SMT] 无法读取器件 XML %s，%s", path, exc)
                return "", None
            time.sleep(.2)

    def tag(node):
        return node.tag.split("}")[-1].lower()

    part = next((n for n in root.iter() if tag(n) == "partdata"), None)
    fields = {tag(n): n for n in part} if part is not None else {}
    package = (fields["packagename"].text or "").strip() if "packagename" in fields else ""
    roi = fields.get("roi")
    if roi is None:
        roi = next((n for n in root.iter() if tag(n) == "roi"), None)
    if roi is not None:
        for child in roi.iter():
            if tag(child) == "a" and child.text:
                try:
                    return package, float(child.text)
                except ValueError:
                    logging.warning("[SMT] XML 角度格式错误 %s", path)
                    break
    return package, None


IMAGE_SUFFIXES = ("_AC.jpg", ".jpg", "_ac.jpg", "_AC.JPG", ".JPG", "_AC.png", ".png")


def _valid_id(array, part):
    return array and part and not any(c in array + part for c in "/\\:@")


def _read_image(folder, stem, original=None):
    for attempt in range(4):
        for suffix in IMAGE_SUFFIXES:
            path = folder / (stem + suffix)
            try:
                raw = path.read_bytes()
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                continue
            if image is not None:
                if original is not None:
                    original.append(raw)
                return path, image
        if attempt < 3:
            time.sleep(0.5)
    logging.warning("[SMT] 图片不可读 %s/%s，保留 AING", folder, stem)
    return None, None


class _BoardReview:
    """一块板共用一个规则快照。同一器件按模型缓存推理结果，逐行写回。"""

    def __init__(self, folder, xml_root, models, settings, history, stage):
        self.folder = folder
        self.xml_root = xml_root
        self.history = history
        self.stage = stage
        _, self.collect, _, self.limit = settings
        self.rules, self.sessions = models.refresh()
        # 缓存检测结果而非最终判定。以规则中最低置信度提取候选，再按窗口筛选。
        self.minimum = {}
        for _, _, _, name, threshold in self.rules or ():
            if name:
                self.minimum[name] = min(self.minimum.get(name, 1.), threshold)
        self.package_rules = any(r[1][2] is not None for r in self.rules or ())
        self.parts = {}
        self.xml_checked = False
        self.xml_folder = None
        self.results = {}
        self.preview_path = self.preview_image = None
        self.sample_hashes = {}
        self.routes = {}
        self.reused = 0
        self.passed = 0

    def _metadata(self, stem, row, required):
        if stem not in self.parts:
            self.stage.set(f"读取器件 XML {self.folder.name}/{stem}")
            if not self.xml_checked:
                self.xml_checked = True
                group, job = (row.get(k, "").strip() for k in ("GROUPNAME", "JOBNAME"))
                # 允许配置 Image、机种、产品或单板目录。
                root = self.xml_root
                board = self.folder.name
                try:
                    if root.name == board and root.is_dir():
                        self.xml_folder = root
                    elif all(x and x not in (".", "..") and not any(c in x for c in "/\\:") for x in (group, job)) and (root / group / job / board).is_dir():
                        self.xml_folder = root / group / job / board
                    else:
                        self.xml_folder = _xml_folder(root, board)
                except OSError as exc:
                    logging.warning("[SMT] XML 路径不可用 %s", exc)
            data = _part_xml(self.xml_folder, stem, required) if self.xml_folder else ("", None)
            if data is None:  # 可选采集未读到 XML，后续角度窗口仍可重试。
                return "", None
            self.parts[stem] = data
            if self.package_rules and not self.parts[stem][0]:
                logging.warning("[SMT] %s/%s 缺少 PackageName，无法匹配封装条件", self.folder.name, stem)
        return self.parts[stem]

    def _predict(self, model, path, image, angle):
        if model == OBB_MODEL_NAME:
            if self.xml_folder is None:
                return None, "no_xml_subfolder", None
            expected = _map_cad_to_image_angle(angle)
            if expected is None:
                return None, "no_expected_angle", None
            self.stage.set(f"OBB复判 {path.stem}")
            det, info = _letterbox_predict_obb(image, self.minimum[model])
            return det, info, expected
        self.stage.set(f"模型复判 {path.stem} {model}")
        if model == FOREIGN_MODEL_NAME:
            return _foreign_score(image, self.minimum[model])
        return cls_score(image, self.sessions.get(model))

    @staticmethod
    def _decide(model, prediction, threshold):
        if prediction is None:
            return False, "exception"
        if model == OBB_MODEL_NAME:
            return _decide_obb(*prediction, threshold)
        if model == FOREIGN_MODEL_NAME:
            confidence, note = prediction
            if confidence is None or confidence > threshold:
                return False, note
            return True, "foreign_ok"
        return decide_cls(*prediction, threshold)

    def review(self, rows):
        # 保留 CSV 原顺序和字段文本。先逐行判定是否允许，再复用同一器件的模型结果。
        for row in rows:
            row["FLAG"] = "AING"
        if not self.rules:
            logging.warning("[SMT] 未加载有效规则，本次全部保留 AING")
            return
        if self.limit > 0 and len(rows) > self.limit:
            logging.warning("[SMT] 缺陷数 %d 超过 max=%d，全部保留 AING", len(rows), self.limit)
            return
        for row in rows:
            ref = row.get("REFID", "").strip()
            code = row.get("PARTCODE", "").strip()
            defect = row["NG_NAME"].strip().casefold()
            array, part = row["ARRAY"].strip(), row["PARTID"].strip()
            stem = f"{array}@{part}"
            if not _valid_id(array, part):
                logging.warning("[SMT] 器件图片编号无效 %r", stem)
                continue
            package, angle = "", None
            if self.package_rules:
                package, angle = self._metadata(stem, row, True)
            route = ref, code, package
            if route not in self.routes:
                trace = {}
                self.routes[route] = match_rules(self.rules, *route, trace=trace), trace
            models, trace = self.routes[route]
            model, threshold = models.get(defect, (None, None))
            if not self.package_rules and (model == OBB_MODEL_NAME or self.collect):
                package, angle = self._metadata(stem, row, model == OBB_MODEL_NAME)
            window = row.get("WINDID", "")
            if not model:
                if self.collect and want_extra() and _valid_id(array, part):
                    try:
                        raw = []
                        file, _ = _read_image(self.folder / 'NGPartImage', stem, raw)
                        if raw:
                            collect_sample(raw=raw[0], ext=file.suffix.lower(), kind='未匹配', model='未匹配',
                                           score=None, threshold=None, device='V4', job=row.get('JOBNAME',''),
                                           board=row.get('BOARD_BARCODE',''),folder=self.folder.name,part=stem,
                                           ref=ref,code=code,package=package,defect=defect,window=window)
                    except Exception:
                        logging.exception('[样本] 未匹配器件无法收集')
                logger.debug("[V4跳过] 器件=%s 位号=%s 料号=%s 封装=%s 窗口=%s NG_NAME=%s | %s，保留 AING",
                             stem, ref, code, package, window, defect, trace.get(defect, trace.get("", "未命中白名单")))
                continue
            key = (array, part, os.path.normcase(model))
            cached = key in self.results
            original = [] if self.collect else None
            if cached:
                self.reused += 1
            else:
                self.stage.set(f"读取图片 {self.folder.name}/{stem}")
                path, image = _read_image(self.folder / "NGPartImage", stem, original)
                if image is None:
                    continue
                try:
                    prediction = self._predict(model, path, image, angle)
                except Exception:
                    logging.exception("[SMT] %s %s 推理失败，保留 AING", stem, model)
                    prediction = None
                self.results[key] = path, prediction
                self.preview_path, self.preview_image = path, image
            path, prediction = self.results[key]
            try:
                ok, note = self._decide(model, prediction, threshold)
            except Exception:
                logging.exception("[SMT] %s %s 判定失败，保留 AING", stem, model)
                ok, note = False, "decision_error"
            row["FLAG"] = "AIOK" if ok else "AING"
            self.stage.set(f"记录结果 {stem}")
            result = "OK" if ok else "NG"
            self.passed += int(ok)
            details = f"{model} threshold={threshold} {note} win={window} cached={int(cached)}"
            logger.debug("[SMT] 器件=%s 窗口=%s NG_NAME=%s %s 复用=%s 结果=%s %s",
                         stem, window, defect, trace[defect], cached, row["FLAG"], note)
            task = next((row[k].strip() for k in ("TASK_ORDER", "TASKORDER", "LOT_NO", "LOTNO", "LOT", "任务令")
                         if row.get(k, "").strip()), "Unknown")
            barcode = row.get("ARRAY_BARCODE", "").strip() or row.get("BOARD_BARCODE", "").strip()
            write_to_history(task, row.get("JOBNAME", ""), barcode,
                             path.stem, defect, result, details)
            logger.info("[V4] %s  %s  位号=%s  窗口=%s  算法=%s  板=%s",
                        path.name, result, ref, window, row["NG_NAME"], barcode or self.folder.name)
            publish(path, row["FLAG"], self.preview_image if path == self.preview_path else None)
            if self.collect in (1, 2):
                copy_image_with_suffix(path, self.history / result, defect, ref)
            if self.collect and (original or self.sample_hashes.get(key)):
                kind = {OBB_MODEL_NAME:'OBB', FOREIGN_MODEL_NAME:'异物'}.get(model,'CLS')
                score = prediction[0] if prediction is not None and kind == 'CLS' else None
                if prediction is None or (kind=='CLS' and score is None):
                    kind = '失败'
                if kind == 'OBB':
                    note = f"{note},cad={angle},exp={prediction[2]}"
                self.sample_hashes[key] = collect_sample(
                    model=model, score=score, threshold=threshold, device='V4',
                    kind=kind, smart=self.collect == 2, note=note, result=result, lot=task,
                    job=row.get("JOBNAME", ""), board=barcode, folder=self.folder.name, part=stem,
                    ref=ref, code=code, package=package, defect=defect, window=window,
                    digest=self.sample_hashes.get(key), image=None if cached else image,
                    raw=original[0] if original else None, ext=path.suffix.lower())


def _board_files(folder):
    with os.scandir(folder) as entries:
        return sorted(Path(e.path) for e in entries if e.name.lower().endswith(".csv") and e.is_file())


def _image_snapshot(directory):
    try:
        with os.scandir(directory) as entries:
            return {Path(e.path): e.stat(follow_symlinks=False) for e in entries
                    if e.is_file(follow_symlinks=False) and e.name.endswith(IMAGE_SUFFIXES)}
    except FileNotFoundError:
        return {}


def _cleanup_archived(folder, images, stems):
    # 只清理本批 CSV 对应且归档期间未被改写的图片。未归档的目录、XML 和无关文件保持原样。
    if _board_files(folder):
        return
    for path, before in images.items():
        stem = path.stem[:-3] if path.stem.lower().endswith("_ac") else path.stem
        if stem not in stems:
            continue
        try:
            now = path.stat()
            if (before.st_size, before.st_mtime_ns) == (now.st_size, now.st_mtime_ns):
                path.unlink()
        except OSError as exc:
            logging.warning("[SMT] 已归档图片清理失败 %s %s", path, exc)
    for directory in (folder / "NGPartImage", folder):
        try:
            directory.rmdir()
        except OSError:
            pass  # 仅移除空目录。


def _process_folder(folder, xml_root, models, settings, history, output, stage):
    stage.set(f"查找CSV {folder.name}")
    sources = _board_files(folder)
    if not sources:
        # 共享盘的 CSV 可能迟到。没有 CSV 不能作为删除图片的依据。
        return False
    for path in (history / "OK", history / "NG", output):
        path.mkdir(parents=True, exist_ok=True)
    stage.set(f"检查图片目录 {folder.name}")
    images = _image_snapshot(folder / "NGPartImage")
    stems = set()
    stage.set(f"读取规则 {folder.name}")
    board = _BoardReview(folder, xml_root, models, settings, history, stage)
    for source in sources:
        stage.set(f"读取CSV {source.name}")
        original, header, rows = _read_csv(source)
        logger.debug("[SMT] 单板=%s CSV=%s 记录=%d", folder.name, source.name, len(rows))
        for row in rows:
            array, part = row["ARRAY"].strip(), row["PARTID"].strip()
            if _valid_id(array, part):
                stems.add(f"{array}@{part}")
        board.review(rows)
        stage.set(f"归档CSV {source.name}")
        _archive_csv(source, original, header, rows, history, output)
    logger.debug("[SMT] 单板=%s 已归档 %d 份 CSV，已复判=%d，判过=%d，复用=%d",
                 folder.name, len(sources), len(board.results) + board.reused, board.passed, board.reused)
    stage.set(f"清理已归档目录 {folder.name}")
    _cleanup_archived(folder, images, stems)
    return True


def _scan_folders(root):
    folders = []
    with os.scandir(root) as entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    folders.append((entry.stat(follow_symlinks=False).st_mtime, Path(entry.path)))
            except FileNotFoundError:
                continue
    return sorted(folders)


def process_all_files(check, directory, xmlPath):
    root, xml_root = Path(directory), Path(xmlPath)
    history, output = root.parent / "history", root.parent / "AI"
    stage = Stage("奔创SMT")
    stop = threading.Event()
    heartbeat = threading.Thread(target=log_heartbeat, args=(stop, (stage,), HEARTBEAT_SECONDS),
                                 daemon=True, name="SMTHeartbeat")
    heartbeat.start()
    try:
        stage.set("启动加载模型")
        models = ReviewModels(RULES_PATH, yolo_obb_session, smt=True)
        models.refresh(startup=True)
        logger.debug("[SMT] 输入=%s XML=%s 规则=%s 输出=%s", root, xml_root, RULES_PATH, output)
        retry_after = {}
        while check:
            try:
                stage.set("扫描单板目录")
                folders = _scan_folders(root)
                now = time.monotonic()
                retry_after = {p: state for p, state in retry_after.items() if state[1] > now}
                for modified, folder in folders:
                    if not check:
                        break
                    if folder in retry_after and retry_after[folder][0] == modified:
                        continue
                    # 每块板开始前读取一次本机配置，同一块板的所有 CSV 使用同一规则快照。
                    settings = read_threshold_from_config()
                    if time.time() - modified < settings[2]:
                        continue
                    try:
                        if not _process_folder(folder, xml_root, models, settings, history, output, stage):
                            # 无 CSV 的旧目录低频复查，目录时间变化后立即恢复正常检查。
                            delay = 10 if time.time() - modified > 300 else POLL_SECONDS
                            retry_after[folder] = (modified, time.monotonic() + delay)
                    except Exception:
                        logging.exception("[SMT] 单板处理异常，保留输入等待重试 %s", folder)
                        retry_after[folder] = (modified, time.monotonic() + 2)
            except OSError:
                logging.exception("[SMT] 共享目录不可访问 %s", root)
            stage.set("空闲")
            stop.wait(POLL_SECONDS)
    finally:
        stop.set()
        heartbeat.join(timeout=1)
