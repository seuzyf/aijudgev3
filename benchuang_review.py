"""奔创 SMT 和 SMT v2 共用的复判规则、二分类模型和阶段日志。"""
import io
import logging
logger = logging.getLogger("aoi." + __name__)
import re
import time
from functools import lru_cache

import cv2
import numpy as np
import onnxruntime as ort

SLOW_SECONDS = 5
RULE_COLUMNS = ('RefID', 'PartCode', 'PackageName', 'Type', 'Model', 'Threshold')
SMT_COLUMNS = ('REFID', 'PARTCODE', 'PackageName', 'NG_NAME', 'Model', 'Threshold')
OBB_MODEL_NAME = 'benchuang_obb.onnx'
FOREIGN_MODEL_NAME = 'feiliao.pt'


@lru_cache(maxsize=1)
def compile_rules(contents, smt=False):
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(contents), read_only=True, keep_links=False)
    rules = []
    try:
        sheet = workbook['规则']
        rows = sheet.iter_rows()
        header = tuple(str(cell.value or '').strip() for cell in next(rows, ()))
        expected = SMT_COLUMNS if smt else RULE_COLUMNS
        width = len(expected)
        field_count = width - 3
        if ([c.casefold() for c in header[:width]] != [c.casefold() for c in expected]
                or any(header[width:])):
            raise ValueError(f"规则表头应为 {expected}")
        for line, cells in enumerate(rows, 2):
            values = ['' if c.value is None else str(c.value).strip() for c in cells]
            if not any(values[:width-1]) and not any(values[width:]):
                continue
            if any(c.data_type in ('f', 'e') for c in cells) or any(values[width:]):
                raise ValueError(f"第 {line} 行仅允许前 {width} 列填写常量")
            if not any(values[:field_count]):
                if smt:
                    # V4 预填算法和模型，用户指定器件范围后才启用这行。
                    logger.debug("[复判规则] 第 %d 行未填器件条件，跳过模板行", line)
                    continue
                raise ValueError(f"第 {line} 行至少填写一个器件字段")
            patterns = []
            for column, expression in zip(expected[:field_count], values[:field_count]):
                # V4 的单独星号表示不限，包含 CSV 字段为空的器件。其他表达式仍按正则编译。
                if not expression or (smt and expression == '*'):
                    patterns.append(None)
                    continue
                try:
                    patterns.append(re.compile(expression, re.IGNORECASE))
                except re.error as exc:
                    raise ValueError(f"第 {line} 行 {column} 正则表达式错误，{exc}") from exc

            type_text, model, raw_threshold = values[field_count:width]
            threshold = None
            types = set()
            if type_text:
                for token in re.split(r'[,，、;；\\/|]', type_text):
                    token = token.strip()
                    if smt and token:
                        types.add(token.casefold())
                        continue
                    match = re.fullmatch(r'(?:type\s*)?([0-9]+)', token, re.IGNORECASE)
                    if not match:
                        raise ValueError(f"第 {line} 行 {expected[field_count]} 无效，{token!r}")
                    types.add(str(int(match.group(1))))
                if smt and model.casefold() == FOREIGN_MODEL_NAME:
                    model = FOREIGN_MODEL_NAME
                elif model and not re.fullmatch(r'[^\\/:*?"<>|\x00-\x1f]+\.onnx', model, re.IGNORECASE):
                    raise ValueError(f"第 {line} 行 Model 需填写完整 .onnx 文件名，不能带路径，收到 {model!r}")
                if model.casefold() == OBB_MODEL_NAME:
                    model = OBB_MODEL_NAME
                if model:
                    try:
                        threshold = float(raw_threshold)
                        if not 0 <= threshold <= 1:
                            raise ValueError
                    except ValueError:
                        logging.warning("[复判规则] %s 第 %d 行 Threshold 缺失或无效 %r，"
                                        "应为 0 到 1，对应报错保留 NG",
                                        "benchuangV4.xlsx" if smt else "benchuangV2.xlsx",
                                        line, raw_threshold)
                        model = None
                        threshold = None
            # 报错列为空时忽略 Model，包括残留的旧文件名。
            rules.append((line, patterns, types, (model or None) if types else None, threshold))
    finally:
        workbook.close()
    logger.info("[复判规则] 已加载 %s，共 %d 条", "奔创SMT" if smt else "奔创SMTv2", len(rules))
    return rules


def match_rules(rules, *fields, trace=None):
    """可选地记录各报错实际采用的行及被覆盖的不同配置。"""
    if trace is not None:
        trace.clear()
    models = {}
    blocked = {}
    sources = {}
    conflicts = {}
    for line, patterns, types, model, threshold in rules:
        if len(fields) != len(patterns):
            raise ValueError('器件字段与规则表不一致')
        # 已知字段冲突时排除该行。缺字段时不能据此放行，也不能排除潜在黑名单。
        conditions = [(pattern, value) for pattern, value in zip(patterns, fields)
                      if pattern is not None]
        if any(value and not pattern.search(value) for pattern, value in conditions):
            continue
        if any(not value for _, value in conditions):
            if model is not None:
                continue
            logger.debug("[复判规则] 器件 %s 字段缺失，无法排除第 %d 行黑名单，按禁判处理", fields, line)
        if not types:  # 报错列留空，无论 Model 是否填写均禁判整颗器件。
            logger.debug("[复判规则] 第 %d 行禁判整颗器件 %s", line, fields)
            return {}
        if model is None:  # Model 留空，只禁判指定报错，优先于任意位置的放行规则。
            logger.debug("[复判规则] 第 %d 行禁判器件 %s 的报错 %s", line, fields, ','.join(sorted(types)))
            for key in types:
                blocked.setdefault(key, line)
        else:
            for algo_type in types:
                if algo_type not in models:
                    models[algo_type] = model, threshold
                    sources[algo_type] = line
                elif trace is not None and models[algo_type] != (model, threshold):
                    conflicts.setdefault(algo_type, []).append(f"第{line}行 {model} 阈值={threshold}")
    for key in blocked:
        models.pop(key, None)
        if trace is not None:
            trace[key] = f"第{blocked[key]}行禁判（模型为空或阈值无效）"
    if trace is not None:
        for key, (name, threshold) in models.items():
            trace[key] = f"采用第{sources[key]}行 {name} 阈值={threshold}"
            if key in conflicts:
                trace[key] += "，同时命中但未采用 " + "、".join(conflicts[key])
    if models and trace is None:
        by_line = {}
        for key in sorted(models):
            by_line.setdefault(sources[key], []).append(key)
        logger.debug("[复判规则] 位号=%s 料号=%s 封装=%s | %s", *fields,
                     "，".join(f"第{line}行 {', '.join(keys)}" for line, keys in by_line.items()))
    elif not models and not blocked:
        logger.debug("[复判规则] 器件 %s 未命中任何规则，保留 NG", fields)
    return models


CLS_IMG_SIZE = 224


def station_options():
    # 现场设备与 AOI 共用 CPU，空闲会话不自旋。
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


class ReviewModels:
    """仅缓存规则表中的 _cls 和 _cls_类别 二分类模型。"""

    def __init__(self, rules_path, obb_session, smt=False):
        self.rules_path = rules_path
        self.obb_session = obb_session
        self.smt = smt
        self.cache = {}

    def _load(self, path):
        if not re.search(r'_cls(?:_.+)?\.onnx$', path.name, re.IGNORECASE):
            logging.error("[复判模型] 不支持的二分类文件名 %s，相关窗口保留 NG", path)
            return None
        try:
            session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'],
                                           sess_options=None if self.smt else station_options())
            outputs = session.get_outputs()
            logits = next((o for o in outputs if o.name == 'logits_defect'), outputs[0])
            shape = logits.shape or []
            if len(shape) != 2 or (isinstance(shape[1], int) and shape[1] != 2):
                raise ValueError(f"二分类输出形状错误 {shape}")
            logger.info("[复判模型] 已加载二分类模型 %s", path)
            return session
        except Exception as exc:
            logging.error("[复判模型] 加载失败 %s，相关窗口保留 NG，%s", path, exc)
            return None

    def refresh(self, startup=False):
        try:
            rules = compile_rules(self.rules_path.read_bytes(), self.smt)
        except Exception as exc:
            logging.error("[复判规则] 无法读取 %s，保留设备结果，%s", self.rules_path, exc)
            return None, {}

        names = dict.fromkeys(name for _, _, types, name, _ in rules
                              if types and name and name not in (OBB_MODEL_NAME, FOREIGN_MODEL_NAME))
        sessions = {}
        current = {}
        for name in names:
            path = self.rules_path.parent / 'model' / name
            if path not in current:
                try:
                    stat = path.stat()
                    signature = (stat.st_mtime_ns, stat.st_size)
                except OSError:
                    signature = None
                cached = self.cache.get(path)
                if cached is None or cached[0] != signature:
                    cached = (signature, self._load(path))
                current[path] = cached
            sessions[name] = current[path][1]
        self.cache = current
        if startup:
            loaded = sum(entry is not None for _, entry in current.values())
            logger.info("[启动] 二分类模型已加载 %d/%d，固定 OBB %s", loaded, len(current),
                         "已加载" if self.obb_session is not None else "未加载")
        return rules, sessions


def cls_score(img_bgr, cls_session):
    """仅返回未舍入的 OK 概率，允许同一器件多个报错分别比较阈值。"""
    if cls_session is None:
        return None, "cls_model_not_loaded"
    if img_bgr is None:
        return None, "cls_no_image"
    try:
        resized = cv2.resize(img_bgr, (CLS_IMG_SIZE, CLS_IMG_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, 0).astype(np.float32)

        out_names = [o.name for o in cls_session.get_outputs()]
        out_vals = cls_session.run(None, {cls_session.get_inputs()[0].name: x})
        logits = out_vals[out_names.index('logits_defect')] if 'logits_defect' in out_names else out_vals[0]

        if logits.shape != (1, 2):
            return None, f"cls_bad_shape{logits.shape}"
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        ok_prob = float(probs[0, 1])
        return ok_prob, ""
    except Exception as e:
        logging.error(f"CLS 推理异常: {e}", exc_info=True)
        return None, "cls_exception"


def decide_cls(score, note, threshold):
    if score is None:
        return False, note
    ok = score >= threshold
    return ok, f"cls_{'ok' if ok else 'ng'}(p={score:.4f},th={threshold})"


def check_cls(img_bgr, threshold, cls_session):
    return decide_cls(*cls_score(img_bgr, cls_session), threshold)


class Stage:
    """每个执行线程独占一个阶段记录。心跳线程只读取内存。"""
    def __init__(self, name):
        self.name = name
        self.current = ('空闲', time.monotonic())

    def set(self, label):
        previous, started = self.current
        now = time.monotonic()
        self.current = (label, now)
        if previous != '空闲' and now - started >= SLOW_SECONDS:
            logging.warning("[耗时] %s %s %.3fs", self.name, previous, now - started)

    def describe(self):
        label, started = self.current
        return f"{self.name}={label}({time.monotonic() - started:.1f}s)"


def log_heartbeat(stop, stages, interval=10):
    next_heartbeat = time.monotonic() + interval
    warned = {}
    while not stop.wait(min(1, interval)):
        now = time.monotonic()
        for stage in stages:
            label, started = stage.current
            if label != '空闲' and now - started >= SLOW_SECONDS and warned.get(stage) != started:
                logging.warning("[慢操作] %s %s 已持续%.1fs", stage.name, label, now - started)
                warned[stage] = started
        if now >= next_heartbeat:
            logger.debug("[心跳] %s", ' '.join(stage.describe() for stage in stages))
            next_heartbeat = now + interval
