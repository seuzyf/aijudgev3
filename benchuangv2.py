from review_preview import publish
from history_store import write_to_history
import cv2
import math
import os
import sys
import time
import shutil
import logging
logger = logging.getLogger("aoi." + __name__)
import re
import getpass
import socket
import threading
import queue
from collections import Counter, deque
from functools import lru_cache
import json
import hashlib as _hashlib
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import onnxruntime as ort

from sample_store import collect_sample, want_extra
from benchuang_runtime import BoardLedger, lower_scan_priority
from benchuang_review import (
    station_options,
    OBB_MODEL_NAME, ReviewModels, Stage as _Stage, check_cls as _check_cls,
    cls_score, decide_cls, log_heartbeat, match_rules as _match_rules,
)

os.environ['PADDLE_USE_MKLDNN'] = '0'

# ================= OBB 模型 226 类（与训练 data.yaml 顺序一致） =================
OBB_CLASS_NAMES = [
    '0226A-01-0', '0226A-01-90', '0226A-01-180', '0226A-01-270',
    '0226A-02-0', '0226A-02-90', '0226A-02-180', '0226A-02-270',
    '0226A-03-0', '0226A-03-90', '0226A-03-180', '0226A-03-270',
    '0302-01-0', '0302-01-90', '0302-01-180', '0302-01-270',
    '0812-0', '0812-90', '0812-180', '0812-270',
    '0903-01-0', '0903-01-90', '0903-01-180', '0903-01-270',
    '0904-0', '0904-90', '0904-180', '0904-270',
    '1304-0', '1304-90', '1304-180', '1304-270',
    '1304B01-0', '1304B01-90', '1304B01-180', '1304B01-270',
    '1304B02-0', '1304B02-90', '1304B02-180', '1304B02-270',
    '1304B03-0', '1304B03-90',
    '1419-01-0', '1419-01-90',
    '1502A01-0', '1502A01-90', '1502A01-180', '1502A01-270',
    '1502A02-0', '1502A02-90', '1502A02-180', '1502A02-270',
    '1502A03-0', '1502A03-90', '1502A03-180', '1502A03-270',
    '1508B01-0', '1508B01-90', '1508B01-180', '1508B01-270',
    '1703-01-0', '1703-01-90', '1703-01-180', '1703-01-270',
    '1904-0', '1904-90',
    '4704-0', '4704-90', '4704-180', '4704-270',
    '4704-02-0', '4704-02-90', '4704-02-180', '4704-02-270',
    '4704-03-0', '4704-03-90', '4704-03-180', '4704-03-270',
    '4704-04-0', '4704-04-90', '4704-04-180', '4704-04-270',
    '4704-05-0', '4704-05-90', '4704-05-180', '4704-05-270',
    '4799-0', '4799-90', '4799-180', '4799-270',
    'MLF6-01-0', 'MLF6-01-90', 'MLF6-01-180', 'MLF6-01-270',
    'OSC-0', 'OSC-90', 'OSC-180', 'OSC-270',
    'OSC-01-0', 'OSC-01-90', 'OSC-01-180', 'OSC-01-270',
    'PAMCB-0', 'PAMCB-90', 'PAMCB-180', 'PAMCB-270',
    'QFN20-01-0', 'QFN20-01-90', 'QFN20-01-180', 'QFN20-01-270',
    'QFN32-01-0', 'QFN32-01-90', 'QFN32-01-180', 'QFN32-01-270',
    'SBD-0', 'SBD-90', 'SBD-180', 'SBD-270',
    'SC0204-0', 'SC0204-90',
    'SC0402-0', 'SC0402-90',
    'SC0603-0', 'SC0603-90',
    'SC0805-01-0', 'SC0805-01-90',
    'SC1206-0', 'SC1206-90',
    'SC1210-0', 'SC1210-90',
    'SD-01-0', 'SD-01-90', 'SD-01-180', 'SD-01-270',
    'SD1714A-0', 'SD1714A-90', 'SD1714A-180', 'SD1714A-270',
    'SL3-01-0', 'SL3-01-90', 'SL3-01-180', 'SL3-01-270',
    'SOD123-0', 'SOD123-90', 'SOD123-180', 'SOD123-270',
    'SOD523-0', 'SOD523-90', 'SOD523-180', 'SOD523-270',
    'SOD882-0', 'SOD882-90', 'SOD882-180', 'SOD882-270',
    'SON8-01-0', 'SON8-01-90', 'SON8-01-180', 'SON8-01-270',
    'SOP16-01-0', 'SOP16-01-90', 'SOP16-01-180', 'SOP16-01-270',
    'SOP4-01-0', 'SOP4-01-90', 'SOP4-01-180', 'SOP4-01-270',
    'SOP8-01-0', 'SOP8-01-90', 'SOP8-01-180', 'SOP8-01-270',
    'SOP8A01-0', 'SOP8A01-90', 'SOP8A01-180', 'SOP8A01-270',
    'SOT223A-0', 'SOT223A-90', 'SOT223A-180', 'SOT223A-270',
    'SOT23-0', 'SOT23-90', 'SOT23-180', 'SOT23-270',
    'SOT23-5-0', 'SOT23-5-90', 'SOT23-5-180', 'SOT23-5-270',
    'SOT89A-0', 'SOT89A-90', 'SOT89A-180', 'SOT89A-270',
    'SPL0707-0', 'SPL0707-90',
    'SPL0707-01-0', 'SPL0707-01-90',
    'SPL0707-02-0', 'SPL0707-02-90',
    'SPL0808-0', 'SPL0808-90', 'SPL0808-180', 'SPL0808-270',
    'SPL0808-01-0', 'SPL0808-01-90',
    'SPL1107-01-0', 'SPL1107-01-90', 'SPL1107-01-180', 'SPL1107-01-270',
    'SPL3-01-0', 'SPL3-01-90', 'SPL3-01-180', 'SPL3-01-270',
    'SPL3-02-0', 'SPL3-02-90', 'SPL3-02-180', 'SPL3-02-270',
    'SR0402-0', 'SR0402-90',
    'SR0603-0', 'SR0603-90',
    'SR0805-0', 'SR0805-90',
    'SRLY8-01-0', 'SRLY8-01-90', 'SRLY8-01-180', 'SRLY8-01-270',
    'TBC-0', 'TBC-90',
]
assert len(OBB_CLASS_NAMES) == 226, f"OBB 类别数应为 226，实际 {len(OBB_CLASS_NAMES)}"

# 本地规则表独立于打包资源。每块板读取一次，同一块板始终使用同一套规则。
RULES_PATH = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().with_name('benchuangV2.xlsx')
DEFAULT_ANGLE_TOL = 20.0   # 角度判定默认容差（度）

# CAD/XML 角度 → 图像四方向（0/90/180/270）
CAD_TO_IMAGE_ANGLE = {
    0.0: 0, 45.0: 0, -315.0: 0, 60.0: 0, -300.0: 0, 300.0: 0, -60.0: 0,
    90.0: 270, -270.0: 270, 135.0: 270, -225.0: 270, 150.0: 270, -210.0: 270,
    30.0: 270, -150.0: 270,
    180.0: 180, -180.0: 180, 225.0: 180, -135.0: 180, 240.0: 180, -120.0: 180,
    120.0: 180, -240.0: 180,
    270.0: 90, -90.0: 90, 315.0: 90, -45.0: 90, 330.0: 90, -30.0: 90,
    210.0: 90, -330.0: 90,
}

logging.basicConfig(
    filename='check.log',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
)

# 固定 OBB 沿用原版的独立会话，不参与规则表的分类模型加载、校验或热更新。
yolo_obb_session = None
providers = ['CPUExecutionProvider']

try:
    yolo_obb_session = ort.InferenceSession("./model/benchuang_obb.onnx", providers=providers, sess_options=station_options())
    logger.info("载入模型：奔创OBB检测模型 (ONNX) 成功")
except Exception as e:
    logging.error(f"OBB模型加载失败: {e}")
    print(f"OBB模型加载提示: {e}")


# ================= 全局常量 =================
MAX_NG_PER_BATCH = 50
RESIDUAL_MIN_AGE_SECONDS = 3600
ORPHAN_MIN_AGE_SECONDS = 3600


# ================= 文件操作日志 =================
_current_board_ctx = {'ts': None, 'stage': 'idle'}


@contextmanager
def board_context(ts=None, stage=''):
    old = dict(_current_board_ctx)
    _current_board_ctx['ts'] = ts or old.get('ts')
    _current_board_ctx['stage'] = stage or old.get('stage')
    try:
        yield
    finally:
        _current_board_ctx.clear()
        _current_board_ctx.update(old)


class FileOpLogger:
    @staticmethod
    def fmt_size(n):
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if n < 1024:
                return f"{n:.1f}{unit}"
            n /= 1024
        return f"{n:.1f}PB"

    @staticmethod
    def short(p, max_len=110):
        p = str(p).replace('\\', '/')
        return p if len(p) <= max_len else "..." + p[-(max_len - 3):]

    @staticmethod
    def log(op, src=None, dst=None, result="OK", extra="", level=logging.DEBUG):
        ts = _current_board_ctx.get('ts') or '-'
        stage = _current_board_ctx.get('stage') or '-'
        parts = [f"[文件操作][板={ts}|{stage}] {op}"]
        if src is not None:
            parts.append(f"src={FileOpLogger.short(src)}")
        if dst is not None:
            parts.append(f"dst={FileOpLogger.short(dst)}")
        if extra:
            parts.append(extra)
        if result != "OK":
            parts.append(f"result={result}")
        logger.log(level, " | ".join(parts))


class FS:
    @staticmethod
    def makedirs(path, exist_ok=True):
        existed = os.path.exists(path)
        os.makedirs(path, exist_ok=exist_ok)
        if not existed and _cached_config[3]:
            FileOpLogger.log("mkdir", src=path)

    @staticmethod
    def copy2(src, dst):
        try:
            os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
        except Exception:
            pass
        t0 = time.time()
        try:
            shutil.copy2(src, dst)
            elapsed = (time.time() - t0) * 1000
            if elapsed >= 500 or _cached_config[3]:
                FileOpLogger.log("复制文件", src=src, dst=dst, extra=f"{elapsed:.1f}ms")
            return True
        except Exception as e:
            FileOpLogger.log("复制失败", src=src, dst=dst, result=str(e), level=logging.WARNING)
            return False

    @staticmethod
    def rmtree(path, ignore_errors=False):
        if not os.path.exists(path):
            return True
        try:
            shutil.rmtree(path, ignore_errors=ignore_errors)
            if os.path.exists(path):
                FileOpLogger.log("删除目录不完整", src=path, result="仍有残留", level=logging.WARNING)
                return False
            FileOpLogger.log("删除目录", src=path)
            return True
        except Exception as e:
            FileOpLogger.log("删除目录失败", src=path, result=str(e),
                             level=logging.WARNING if not ignore_errors else logging.DEBUG)
            return ignore_errors

    @staticmethod
    def replace(src, dst):
        try:
            os.replace(src, dst)
            FileOpLogger.log("原子替换", src=src, dst=dst)
            return True
        except Exception as e:
            FileOpLogger.log("原子替换失败", src=src, dst=dst, result=str(e), level=logging.WARNING)
            return False

    @staticmethod
    def write_text(path, content, encoding='utf-8-sig'):
        try:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            with open(path, 'w', encoding=encoding, newline='') as f:
                f.write(content)
                f.flush()
                try:
                    f.fsync(f.fileno())
                except Exception:
                    pass
            size = os.path.getsize(path)
            FileOpLogger.log("写入文件", src=path, extra=FileOpLogger.fmt_size(size))
            return True
        except Exception as e:
            FileOpLogger.log("写入文件失败", src=path, result=str(e), level=logging.WARNING)
            return False


# ================= 配置读取 =================
_cached_config = (0.5, 0, 1.0, 0, "", 0)
_last_config_mtime = 0


def read_threshold_from_config(config_path='config.txt', directory='.'):
    global _cached_config, _last_config_mtime
    default_okrange, default_collect, default_lag, default_debug = 0.5, 0, 1.0, 0
    default_max_ng = 0
    parent_dir = os.path.dirname(os.path.abspath(directory)) if directory else '.'
    default_shopfloor = os.path.join(parent_dir, "ShopFloor")

    try:
        if not os.path.exists(config_path):
            with open(config_path, 'w', encoding='utf-8-sig') as f:
                f.write(f"okRange={default_okrange}\ncollect={default_collect}\n"
                        f"lag={default_lag}\ndebug={default_debug}\n"
                        f"shopfloor={default_shopfloor}\nmax={default_max_ng}\n")
            return default_okrange, default_collect, default_lag, default_debug, default_shopfloor, default_max_ng

        current_mtime = os.path.getmtime(config_path)
        if current_mtime == _last_config_mtime:
            return _cached_config

        encoding_used = 'utf-8-sig'
        try:
            with open(config_path, 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            encoding_used = 'gbk'
            with open(config_path, 'r', encoding='gbk') as f:
                lines = f.readlines()

        okrange_value, collect_value, lag_value, debug_value = default_okrange, default_collect, default_lag, default_debug
        shopfloor_value = default_shopfloor
        max_ng_value = default_max_ng
        parsed_keys = set()

        for line in lines:
            line = line.strip()
            if not line or '=' not in line:
                continue
            parts = line.split("=", 1)
            key = parts[0].strip()
            val = parts[1].strip()
            if key == "okRange":
                continue  # V2 阈值由工作簿提供，保留原配置元组的位置。
            elif key == "collect":
                collect_value = int(val); parsed_keys.add(key)
            elif key == "lag":
                lag_value = float(val); parsed_keys.add(key)
            elif key == "debug":
                debug_value = int(val); parsed_keys.add(key)
            elif key == "shopfloor":
                shopfloor_value = val; parsed_keys.add(key)
            elif key == "max":
                try:
                    max_ng_value = int(val)
                except ValueError:
                    max_ng_value = default_max_ng
                parsed_keys.add(key)

        append_lines = []
        if "shopfloor" not in parsed_keys:
            append_lines.append(f"shopfloor={default_shopfloor}\n")
        if "max" not in parsed_keys:
            append_lines.append(f"max={default_max_ng}\n")
        if append_lines:
            try:
                with open(config_path, 'a', encoding=encoding_used) as f:
                    for line in append_lines:
                        f.write(line)
            except Exception as append_err:
                logging.error(f"配置文件补齐字段失败: {append_err}")

        _cached_config = (okrange_value, collect_value, lag_value, debug_value, shopfloor_value, max_ng_value)
        _last_config_mtime = current_mtime
        logger.debug(f"配置已更新: 阈值来自 benchuangV2.xlsx, collect={collect_value}, lag={lag_value}, "
                     f"debug={debug_value}, shopfloor={shopfloor_value}, max={max_ng_value}")
        return _cached_config
    except Exception as e:
        logging.error(f"配置读取失败: {e}")
        return (default_okrange, default_collect, default_lag, default_debug, default_shopfloor, default_max_ng)


# ================= 目录稳定检测 =================
@lru_cache(maxsize=16)
def _remote_drive(drive):
    if os.name != 'nt' or not drive:
        return False
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(drive + '\\') == 4


def _is_network_path(path):
    return path.startswith(('\\\\', '//')) or _remote_drive(os.path.splitdrive(path)[0])


def get_folder_signature(dir_path):
    # Windows 的 scandir 直接复用目录枚举返回的文件大小和修改时间。
    total_size = total_files = 0
    latest_mtime = 0.0
    pending = [dir_path]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    st = entry.stat(follow_symlinks=False)
                    total_size += st.st_size
                    total_files += 1
                    latest_mtime = max(latest_mtime, st.st_mtime)
    return total_files, total_size, latest_mtime


def wait_io_for_path(dir_path, base_lag, *, require_stable=False):
    sample_interval = max(0.2, float(base_lag))
    max_rounds = 3
    prev_sig = get_folder_signature(dir_path)
    for _ in range(max_rounds):
        time.sleep(sample_interval)
        curr_sig = get_folder_signature(dir_path)
        if curr_sig == prev_sig:
            logger.debug(f"[IO稳定] 目录已稳定，可安全处理: {dir_path} (signature={curr_sig})")
            return True
        prev_sig = curr_sig
    if require_stable:
        logging.warning("[IO稳定] 目录持续更新，保留源目录等待下一轮 %s", dir_path)
        return False
    logging.warning(f"[IO稳定] 目录持续更新超过 {max_rounds * sample_interval:.1f}s，为避免长期阻塞仍继续处理: {dir_path}")


# 台账仅由复判主线程访问，队列为空时不查库。
_ledger = None
_NGBUFFER_CONSUMED_MAX_AGE = 7 * 86400


def _mark_ok_board_handled(timestamp):
    if timestamp:
        _ledger.save('ok', [str(timestamp)])
        logger.debug("[OK板同步] 已标记 OK 板时间戳: %s", timestamp)


def _is_ok_board_handled(timestamp):
    saved = _ledger.lookup('ok', str(timestamp)) if timestamp else None
    return saved is not None and time.time() - saved < 7 * 86400


def _inspection_id(buffer_src, bp):
    # 设备检测时间来自板路径。CSV 行号可以重排，复制文件的修改时间也会变。
    source = os.path.normcase(os.path.abspath(buffer_src))
    stamp = parse_ngbuffer_record(('', bp))
    digest = _hashlib.sha256((source + '\0' + bp).encode('utf-8')).hexdigest()
    return f"{stamp or 'unknown'}:{digest}"


def _mark_ngbuffer_consumed(records, buffer_src):
    _ledger.save('queue', (_inspection_id(buffer_src, bp) for _, bp in records))


def _pending_inspections(records, buffer_src, reported):
    now = time.time()
    pending, skipped = [], set()
    for key, bp in records:
        identity = _inspection_id(buffer_src, bp)
        saved = _ledger.lookup('queue', identity)
        if saved is None:
            # 旧版没有记录输入目录，只在原始键完整命中且仍有效时兼容。
            legacy = _hashlib.md5(f"{key}|{bp}".encode('utf-8', errors='ignore')).hexdigest()
            saved = _ledger.lookup('queue', legacy)
        if saved is None or not 0 <= now - saved < _NGBUFFER_CONSUMED_MAX_AGE:
            pending.append((key, bp))
            continue
        if identity not in reported and identity not in skipped:
            logger.info("[NGBuffer去重] 跳过已回写记录 检测时间=%s 序号=%s 上次回写=%s 来源=%s",
                        parse_ngbuffer_record((key, bp)), key,
                        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(saved)), buffer_src)
        skipped.add(identity)
    reported.clear()
    reported.update(skipped)
    return pending


# ================= 指纹 / 归一化 / MD5 =================
def _folder_sig(dir_path):
    total_size = 0
    total_files = 0
    latest_mtime = 0.0
    try:
        for root, _, files in os.walk(dir_path):
            for f in files:
                try:
                    st = os.stat(os.path.join(root, f))
                    total_size += st.st_size
                    total_files += 1
                    if st.st_mtime > latest_mtime:
                        latest_mtime = st.st_mtime
                except Exception:
                    pass
    except Exception:
        pass
    return (total_files, total_size, round(latest_mtime, 3))


def _normalize_filename(name):
    base, ext = os.path.splitext(name)
    if base.upper().endswith('_AC'):
        base = base[:-3]
    return base + ext


def _file_md5(path, chunk_size=65536):
    try:
        h = _hashlib.md5()
        with open(path, 'rb') as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _check_dst_has_board_marker(dst_path):
    if not os.path.isdir(dst_path):
        return False
    return (os.path.exists(os.path.join(dst_path, "Total result OK.xml")) or
            os.path.exists(os.path.join(dst_path, "Total result NG.xml")))


def _check_board_complete(src_path, dst_path):
    if not os.path.isdir(src_path):
        return (False, ["源目录不存在"])
    if not os.path.isdir(dst_path):
        return (False, ["目标目录不存在"])

    missing = []
    total_checked = 0
    for root, _, files in os.walk(src_path):
        rel = os.path.relpath(root, src_path)
        dst_root = os.path.join(dst_path, rel) if rel != '.' else dst_path

        dst_index = {}
        try:
            for df in os.listdir(dst_root):
                df_path = os.path.join(dst_root, df)
                if os.path.isfile(df_path):
                    norm = _normalize_filename(df)
                    if norm not in dst_index or df == norm:
                        dst_index[norm] = df_path
        except Exception:
            pass

        for f in files:
            total_checked += 1
            src_f = os.path.join(root, f)
            tag = f if rel == '.' else f"{rel}/{f}"
            norm_f = _normalize_filename(f)
            matched = dst_index.get(norm_f)
            if matched is None:
                missing.append(tag)
                continue
            s_md5 = _file_md5(src_f)
            d_md5 = _file_md5(matched)
            if s_md5 is None or d_md5 is None:
                try:
                    if os.path.getsize(src_f) != os.path.getsize(matched):
                        missing.append(f"{tag}(size)")
                except Exception:
                    missing.append(f"{tag}(无法比较)")
                continue
            if s_md5 != d_md5:
                missing.append(f"{tag}(内容)")

    FileOpLogger.log("完整性检查", src=src_path, dst=dst_path,
                     extra=f"检查{total_checked}个文件, 缺失{len(missing)}",
                     level=logging.DEBUG if len(missing) == 0 else logging.WARNING)
    return (len(missing) == 0, missing)


# 只删除单板目录，保留设备的 Image、产品和批次等父目录。
def _clean_source_board(src_path):
    if not os.path.exists(src_path):
        return True

    for attempt in range(3):
        try:
            shutil.rmtree(src_path)
            if not os.path.exists(src_path):
                FileOpLogger.log("清理源目录成功", src=src_path)
                return True
        except Exception as e:
            FileOpLogger.log("清理源目录重试", src=src_path,
                             result=f"第{attempt+1}次:{e}", level=logging.WARNING)
            if attempt < 2:
                time.sleep(0.5)

    deleted_files = 0
    failed_files = 0
    try:
        for root, dirs, files in os.walk(src_path, topdown=False):
            for name in files:
                try:
                    os.remove(os.path.join(root, name))
                    deleted_files += 1
                except Exception:
                    failed_files += 1
            for name in dirs:
                d = os.path.join(root, name)
                try:
                    if not os.listdir(d):
                        os.rmdir(d)
                except Exception:
                    pass
        if os.path.exists(src_path):
            try:
                os.rmdir(src_path)
            except Exception:
                pass
    except Exception as e:
        FileOpLogger.log("清理源目录兜底异常", src=src_path, result=str(e), level=logging.WARNING)

    if not os.path.exists(src_path):
        FileOpLogger.log("清理源目录成功(逐个)", src=src_path,
                         extra=f"删文件={deleted_files}")
        return True

    FileOpLogger.log("源清理失败", src=src_path,
                     result=f"删{deleted_files}失败{failed_files}",
                     level=logging.WARNING)
    return False


# ================= 时间戳目录查找 =================
_board_index = {}
_last_parent = {}


def find_timestamp_dir(base_dir, timestamp):
    # 优先命中只读扫描快照或上块板的程序目录，避免逐个查询历史板。
    indexed = _board_index.get((base_dir, timestamp))
    if indexed and os.path.isdir(indexed):
        _last_parent[base_dir] = os.path.dirname(indexed)
        return indexed
    if base_dir in _last_parent:
        candidate = os.path.join(_last_parent[base_dir], timestamp)
        if os.path.isdir(candidate):
            return candidate

    direct = os.path.join(base_dir, timestamp)
    if os.path.isdir(direct):
        _last_parent[base_dir] = base_dir
        return direct

    try:
        for group in os.scandir(base_dir):
            if not group.is_dir(follow_symlinks=False):
                continue
            for prod in os.scandir(group.path):
                if not prod.is_dir(follow_symlinks=False):
                    continue
                candidate = os.path.join(prod.path, timestamp)
                if os.path.isdir(candidate):
                    _last_parent[base_dir] = os.path.dirname(candidate)
                    return candidate
                for lot in os.scandir(prod.path):
                    if _is_timestamp(lot.name) or not lot.is_dir(follow_symlinks=False):
                        continue
                    candidate = os.path.join(lot.path, timestamp)
                    if os.path.isdir(candidate):
                        _last_parent[base_dir] = os.path.dirname(candidate)
                        return candidate
    except (OSError, PermissionError) as e:
        logging.warning(f"[查找] 定向搜索失败: {e}")
    return None


# ================= 原子写 =================
def _atomic_write_text(filepath, content, expected, encoding='utf-8-sig', max_retries=5, retry_delay=0.2):
    dir_path = os.path.dirname(filepath) or '.'
    FS.makedirs(dir_path)
    tmp = os.path.join(dir_path, f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}.csv")

    try:
        with open(tmp, 'w', encoding=encoding, newline='') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
    except Exception as e:
        logging.warning("[NGBuffer] 写临时文件失败 %s，目标=%s %s", tmp, filepath, _buffer_error(e))
        try:
            os.remove(tmp)
        except Exception:
            pass
        return False

    try:
        for attempt in range(max_retries):
            try:
                # 每次替换前重新读取，设备已追加则让上层重新合并。
                stage = "替换前读取"
                if _read_buffer_once(filepath) != expected:
                    logging.warning("[NGBuffer] 内容已变化，保留现场文件并重新合并: %s", filepath)
                    return False
                stage = "原子替换"
                os.replace(tmp, filepath)
                tmp = None
                FileOpLogger.log("原子写入NGBuffer", dst=filepath, extra=f"{len(content)}字符")
                return True
            except OSError as exc:
                if attempt + 1 >= max_retries:
                    logging.warning("[NGBuffer] %s失败 %s，尝试%d次，%s", stage, filepath,
                                    max_retries, _buffer_error(exc))
                    return False
                _retry_warning("NGBuffer" + stage, filepath, exc)
                time.sleep(retry_delay * (attempt + 1))
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logging.warning("[NGBuffer] 临时文件清理失败 %s %s", tmp, exc)
    return False


@lru_cache(maxsize=4096)
def _collection_index(folder, stem, ext):
    # 重启后通过倍增和二分定位空闲编号，避免每次从 1 查到几千。
    def occupied(i):
        suffix = f"_{i}" if i else ""
        return os.path.exists(os.path.join(folder, stem + suffix + ext))

    if not occupied(0):
        return [0]
    lo, hi = 0, 1
    while occupied(hi):
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if occupied(mid):
            lo = mid
        else:
            hi = mid
    return [hi]


def copy_image_with_suffix(src_path, dest_folder, ngtype, result, device_code=None, ref_id=None, raw=None):
    name, ext = os.path.splitext(os.path.basename(src_path))
    if device_code:
        name += '_' + device_code.replace('@', '_').replace('/', '_')
    stem = f"{name}_{str(ngtype).replace('/', '')}_{result}"
    index = _collection_index(dest_folder, stem, ext)
    while True:
        suffix = f"_{index[0]}" if index[0] else ""
        filename = stem + suffix + ext
        dest = os.path.join(dest_folder, filename)
        created = False
        try:
            with open(dest, 'xb') as output:
                created = True
                if raw is None:
                    with open(src_path, 'rb') as source:
                        shutil.copyfileobj(source, output)
                else:
                    output.write(raw)
            index[0] += 1
            return filename
        except FileExistsError:
            index[0] += 1
        except OSError as exc:
            logging.warning("[采集] 写入原图失败 位号=%s %s %s", ref_id, dest, exc)
            if created:
                try:
                    os.unlink(dest)
                except OSError as cleanup_error:
                    logging.warning("[采集] 清理不完整文件失败 %s", cleanup_error)
            return None


# ================= ResultData / ShopFloor =================
def update_resultdata_xml(xml_path, ai_ok_window_ids, fully_ok_part_ids):
    if not os.path.exists(xml_path) or not (ai_ok_window_ids or fully_ok_part_ids):
        return False
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        modified = False
        for item in list(root):
            if item.tag != 'Item':
                continue
            insp_defect = item.find('.//InspectionResult_Defect')
            if insp_defect is None:
                continue
            part_id_node = insp_defect.find('PartID')
            if part_id_node is None or not part_id_node.text:
                continue
            part_id = part_id_node.text.strip()
            if part_id in fully_ok_part_ids:
                root.remove(item)
                modified = True
                logger.debug(f"  --> [ResultData清理] 器件 {part_id} 所有 NG 窗口均复判为OK，已移除该器件节点")
                continue
            if part_id in ai_ok_window_ids:
                ok_winds_for_part = ai_ok_window_ids[part_id]
                mount_param = insp_defect.find('mountParam')
                if mount_param is not None:
                    cleared_wnd_count = 0
                    for insp_param in list(mount_param.findall('InspParamTemp_Defect')):
                        matched_win_id = None
                        s_wind_id_node = insp_param.find('.//sWindId')
                        if s_wind_id_node is not None and s_wind_id_node.text:
                            matched_win_id = s_wind_id_node.text.strip()
                        else:
                            wnd_name_node = insp_param.find('.//wndName')
                            if wnd_name_node is not None and wnd_name_node.text:
                                name = wnd_name_node.text.strip()
                                if name.startswith('window'):
                                    matched_win_id = name[6:]
                        if matched_win_id in ok_winds_for_part:
                            for tag, val in [('m_bOk', '1'), ('DefectCode', '0'),
                                             ('nDefectWnd', '0'), ('nDefectAlgoID', '0')]:
                                n = insp_param.find(tag)
                                if n is not None:
                                    n.text = val
                            for bisok_node in insp_param.findall('.//bIsOK'):
                                bisok_node.text = 'true'
                            cleared_wnd_count += 1
                            modified = True
                            logger.debug(f"  --> [ResultData修改] 器件 {part_id} 窗口 {matched_win_id} 属性已修改为OK状态")
                    if cleared_wnd_count > 0:
                        m_n_defect_wnd_node = insp_defect.find('m_nDefectWnd')
                        if m_n_defect_wnd_node is not None and m_n_defect_wnd_node.text:
                            try:
                                current_cnt = int(m_n_defect_wnd_node.text)
                                m_n_defect_wnd_node.text = str(max(0, current_cnt - cleared_wnd_count))
                                logger.debug(f"  --> [ResultData计数] 器件 {part_id} 的 m_nDefectWnd (NG计数) 已减去 {cleared_wnd_count}")
                            except ValueError:
                                pass
        if modified:
            tmp_xml = xml_path + f".tmp_{uuid.uuid4().hex[:8]}"
            try:
                tree.write(tmp_xml, encoding='utf-8', xml_declaration=True)
                if FS.replace(tmp_xml, xml_path):
                    logger.debug(f"  --> [ResultData同步] 成功保存更新: {xml_path}")
            except Exception as e:
                FileOpLogger.log("XML覆写失败", src=xml_path, result=str(e), level=logging.WARNING)
                try:
                    os.remove(tmp_xml)
                except Exception:
                    pass
        else:
            logging.warning(f"  --> [ResultData同步] 未在 {xml_path} 中找到需要修改或清理的匹配记录")
        return True
    except Exception as e:
        logging.error(f"处理 ResultData.xml 状态同步时发生异常: {e}")
        return False


def _write_shopfloor_xml(shopfloor_dir, board_code, timestamp_str, raw_path,
                         begin_time, end_time, test_component, task_order,
                         program_name, m_name, components, suffix=''):
    FS.makedirs(shopfloor_dir)
    sf_filename = f"{board_code}_{timestamp_str}{suffix}.xml"
    sf_filepath = os.path.join(shopfloor_dir, sf_filename)
    sf_content = (
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<Board FullImagePath="{raw_path}" EndTestTime="{end_time}" BeginTestTime="{begin_time}" '
        f'UserId="administrator" TestComponent="{test_component}" Barcode="{board_code}" LotName="{task_order}" '
        f'ProgramName="{program_name}" MachineName="{m_name}">\n'
    )
    for comp in components:
        sf_content += (
            f'  <Component Model="{comp["Model"]}" PartNumber="{comp["PartNumber"]}" '
            f'UserFaultInfo="OK-AI" MachineFaultInfo="{comp["MachineFaultInfo"]}" '
            f'WindowNum="{comp["WindowNum"]}" BoardNum="1" Name="{comp["Name"]}">\n'
            f'    <ImagePath>{comp["ImagePath"]}</ImagePath>\n'
            f'  </Component>\n'
        )
    sf_content += f'</Board>'
    FS.write_text(sf_filepath, sf_content, encoding='utf-8')
    return sf_filepath, sf_content


def _count_ng_windows(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        logging.warning(f"[窗口统计] XML 解析失败: {xml_path}, 错误: {e}")
        return 0

    container_nodes = root.findall('.//RawDataContainer') or root.findall('.//RAWDATACONTAINER')
    loop_nodes = container_nodes if container_nodes else (root.findall('.//PartData') or root.findall('.//PARTDATA'))

    total_enabled = 0
    for node in loop_nodes:
        window_nodes = (node.findall('.//WindowData')
                        or node.findall('.//WINDOWDATA')
                        or node.findall('.//windowdata'))
        for window in window_nodes:
            enable_node = None
            for e_tag in ['ENABLE', 'Enable', 'enable', 'IsEnable']:
                enable_node = window.find(e_tag)
                if enable_node is not None:
                    break
            if (enable_node is not None and enable_node.text
                    and enable_node.text.strip().lower() == 'true'):
                total_enabled += 1
    return total_enabled


# ================= ★ OBB / CLS 推理辅助 =================
def _angular_diff(a, b):
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def _split_cls_name(cls_name):
    parts = cls_name.rsplit('-', 1)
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


def _resolve_inspection_angles(xml_angle, part_id, win_id, resultdata_window_params):
    rd = resultdata_window_params.get(part_id, {}).get(win_id, {})
    for key in ('dStdRotate', 'partAngle'):
        if key in rd:
            m = _map_cad_to_image_angle(rd[key])
            if m is not None:
                return rd[key], m
    return xml_angle, _map_cad_to_image_angle(xml_angle)


def _resolve_angle_tolerance(part_id, win_id, resultdata_window_params, default=DEFAULT_ANGLE_TOL):
    rd = resultdata_window_params.get(part_id, {}).get(win_id, {})
    if 'dTeachRotate' in rd:
        try:
            return float(rd['dTeachRotate'])
        except (ValueError, TypeError):
            pass
    return default


def _mount_property(window, part):
    # 新格式的 PropertyType 在窗口，旧格式也可能放在 PartData。
    for source, node in (('WindowData', window), ('PartData', part)):
        for child in node:
            if child.tag.lower() == 'propertytype' and child.text:
                value = child.text.strip()
                return value.lower() == 'mount', f"{source}.PropertyType={value or '空'}"
    return False, "XML 缺少 PropertyType 或值为空"


def _extract_xml_angle(part_node):
    for child in part_node.iter():
        tag_name = child.tag.split('}')[-1].lower()
        if tag_name == 'roi':
            for sub in child.iter():
                sub_tag = sub.tag.split('}')[-1].lower()
                if sub_tag == 'a' and sub.text is not None:
                    try:
                        return float(sub.text.strip())
                    except ValueError:
                        pass
            break
    return None


def _letterbox_predict_obb(img_bgr, conf_thres):
    """OBB 推理；conf_thres 由外部传入（规则表 Threshold）"""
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
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        dw = (model_w - new_w) / 2
        dh = (model_h - new_h) / 2
        top = int(round(dh - 0.1)); bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1)); right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))

        blob = padded[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0)

        preds = yolo_obb_session.run(None, {yolo_obb_session.get_inputs()[0].name: blob})[0]

        if preds.ndim == 3:
            preds = preds[0]
        feat_dim = 4 + len(OBB_CLASS_NAMES) + 1
        if preds.shape[0] == feat_dim:
            preds = preds.T
        elif preds.shape[1] != feat_dim:
            return None, f"obb_bad_shape{preds.shape}"

        cx_all = preds[:, 0]; cy_all = preds[:, 1]
        w_all  = preds[:, 2]; h_all  = preds[:, 3]
        cls_scores = preds[:, 4:4 + len(OBB_CLASS_NAMES)]
        angle_all  = preds[:, 4 + len(OBB_CLASS_NAMES)]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs   = cls_scores[np.arange(len(cls_ids)), cls_ids]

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
        cls_name = OBB_CLASS_NAMES[cls_id] if 0 <= cls_id < len(OBB_CLASS_NAMES) else "UNK"

        return {
            'cls_id': cls_id, 'cls_name': cls_name, 'conf': conf,
            'cx': orig_x, 'cy': orig_y, 'w': orig_w, 'h': orig_h,
            'xywhr': [orig_x, orig_y, orig_w, orig_h, angle_rad],
            'angle_rad': angle_rad,
        }, f"cls={cls_name},conf={conf:.3f}"
    except Exception as e:
        logging.error(f"OBB 推理异常: {e}", exc_info=True)
        return None, "obb_exception"


def _fuse_obb_angle(xywhr, cls_id):
    """OBB 回归角(CW) + 类别方向分支 → 最终精确角度(0~360, CCW)"""
    cx, cy, w, h, angle_rad = [float(v) for v in xywhr]
    cls_name = OBB_CLASS_NAMES[int(cls_id)] if 0 <= int(cls_id) < len(OBB_CLASS_NAMES) else "UNK"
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


def _check_obb_existence(img_bgr, conf_thres):
    """Type 1/2/9：检测框存在 + FOV中心点(图像中心)在框内 + conf>=阈值"""
    det, info = _letterbox_predict_obb(img_bgr, conf_thres)
    if det is None:
        return False, f"no_det({info})"
    h_img, w_img = img_bgr.shape[:2]
    fx, fy = w_img / 2.0, h_img / 2.0
    x1 = det['cx'] - det['w'] / 2.0
    y1 = det['cy'] - det['h'] / 2.0
    x2 = det['cx'] + det['w'] / 2.0
    y2 = det['cy'] + det['h'] / 2.0
    if not (x1 <= fx <= x2 and y1 <= fy <= y2):
        return False, f"fov_outside({info})"
    return True, f"exist_ok({info})"


def _check_obb_angle(img_bgr, expected_img_angle, conf_thres, tol_deg):
    """Type 3/6：OBB 融合角与期望角差 <= tol_deg 且 conf>=阈值"""
    det, info = _letterbox_predict_obb(img_bgr, conf_thres)
    if det is None:
        return False, f"no_det({info})"
    fused, dir_branch = _fuse_obb_angle(det['xywhr'], det['cls_id'])
    if fused is None:
        return False, f"no_dir_branch({info})"
    diff = _angular_diff(fused, expected_img_angle)
    if diff <= float(tol_deg):
        return True, f"angle_ok(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})"
    return False, f"angle_ng(det={fused:.1f},exp={expected_img_angle},diff={diff:.1f},tol={tol_deg:.0f},branch={dir_branch},{info})"


def _load_part_image(folder_path, parent_id, part_id, ref_id, original=None):
    # ---- 定位裁剪图 ----
    candidate_images = []
    try:
        all_files = os.listdir(folder_path)
    except Exception:
        all_files = []
    prefix = f"{parent_id}@{part_id}"
    for f in all_files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            stem = os.path.splitext(f)[0]
            if stem == prefix or stem.startswith(prefix + '_'):
                candidate_images.append(f)
    selected_image = None
    for f in candidate_images:
        if '_AC' in f:
            selected_image = f
            break
    if selected_image is None and candidate_images:
        selected_image = candidate_images[0]

    if selected_image:
        image_path = os.path.join(folder_path, selected_image)
        image_name = selected_image
        found = True
    else:
        suffixes = ['', '_AC', '_ac']
        extensions = ['.jpg', '.png']
        alt_names = []
        for suf in suffixes:
            for ext in extensions:
                alt_names.append(f"{parent_id}@{part_id}{suf}{ext}")
                alt_names.append(f"{part_id}{suf}{ext}")
        alt_names = list(dict.fromkeys(alt_names))
        image_name = f"{parent_id}@{part_id}_AC.jpg"
        image_path = os.path.join(folder_path, image_name)
        found = False
        if os.path.exists(image_path):
            found = True
        else:
            for alt in alt_names:
                alt_path = os.path.join(folder_path, alt)
                if os.path.exists(alt_path):
                    image_path = alt_path
                    image_name = alt
                    found = True
                    break
    if not found:
        logging.warning(f"图片不存在，跳过器件: {image_name} (位号: {ref_id})")
        return None, None, None

    try:
        raw = np.fromfile(image_path, dtype=np.uint8)
        img_for_dim = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if original is not None:
            original.append(raw)
    except Exception:
        img_for_dim = None
    if img_for_dim is None:
        logging.warning(f"无法读取图片: {image_path} (位号: {ref_id})")
        return None, None, None
    return image_path, image_name, img_for_dim


# ======================================================================
# process_single_xml（核心复判）
# ======================================================================
def process_single_xml(xml_path, folder_path, okrange, collect, okPath, ngPath, shopfloor_dir, src_base, dst_base,
                       review_models=None):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        logging.error(f"XML 文件解析失败 {xml_path}: {e}")
        return False

    rules, sessions = (review_models or ReviewModels(RULES_PATH, yolo_obb_session)).refresh()
    if rules is None:
        return False

    def get_text_ignore_case(node, tags):
        if node is None:
            return "Unknown"
        for tag in tags:
            val = node.findtext(f'.//{tag}')
            if val:
                return val
        return "Unknown"

    board_code = "Unknown"
    program_name = "Unknown"
    task_order = "Unknown"
    raw_path = ""
    part_count_from_xml = "1"
    info_dict = {}

    if root.text:
        part_match = re.search(r'Board\s+Part\s+Count\s+Part\s*:\s*(\d+)', root.text, re.IGNORECASE)
        if part_match:
            part_count_from_xml = part_match.group(1)
        barcode_match = re.search(r'Barcode\s+Result\s*:\s*([^;]+)', root.text, re.IGNORECASE)
        if barcode_match:
            board_code = barcode_match.group(1).strip()
        for item in root.text.split(';'):
            item = item.strip()
            if ':' in item:
                key, val = item.split(':', 1)
                norm_key = re.sub(r'\s+', ' ', key.strip().lower())
                info_dict[norm_key] = val.strip()
        if 'lot no' in info_dict and info_dict['lot no']:
            task_order = info_dict['lot no']
        if 'job name' in info_dict and info_dict['job name']:
            raw_job = info_dict['job name']
            program_name = raw_job.split('/')[-1].strip()
        if 'board full image path' in info_dict and info_dict['board full image path']:
            raw_path = info_dict['board full image path']
            if board_code == "Unknown":
                filename = raw_path.replace('\\', '/').split('/')[-1]
                base_filename = os.path.splitext(filename)[0]
                prefix = f"{program_name}_"
                if base_filename.startswith(prefix):
                    board_code = base_filename[len(prefix):]
                else:
                    board_code = base_filename

    if board_code == "Unknown":
        board_code = get_text_ignore_case(root, ['Barcode', 'BARCODE', 'barcode'])
    if program_name == "Unknown":
        program_name = get_text_ignore_case(root, ['JobName', 'JOBNAME', 'Jobname'])
    if task_order == "Unknown":
        task_order = get_text_ignore_case(root, ['LotNo', 'LOTNO', 'Lotno'])
    if board_code != "Unknown":
        board_code = board_code.strip('_')

    # ---- ResultData.xml 预读 ----
    resultdata_ok_windows = {}
    resultdata_part_info = {}
    resultdata_window_params = {}
    try:
        parts_path = Path(folder_path).parts
        if 'Image' in parts_path:
            idx = parts_path.index('Image')
            new_parts = list(parts_path)
            new_parts[idx] = 'TempInspResult'
            resultdata_xml_path = Path(*new_parts) / "ResultData.xml"
            if resultdata_xml_path.exists():
                rd_tree = ET.parse(resultdata_xml_path)
                for part_node in rd_tree.getroot().iter('InspectionResult_Defect'):
                    part_id_node = part_node.find('PartID')
                    if part_id_node is None or not part_id_node.text:
                        continue
                    p_id = part_id_node.text.strip()
                    defect_code = part_node.findtext('DefectCode') or "Unknown"
                    part_code = part_node.findtext('PartCode') or "Unknown"
                    ref_id = part_node.findtext('RefID') or "Unknown"
                    resultdata_part_info[p_id] = {'defect_code': defect_code, 'part_code': part_code, 'ref_id': ref_id}
                    ok_set = set()
                    win_param_map = {}
                    for insp_param in part_node.iter('InspParamTemp_Defect'):
                        win_id_local = None
                        s_wind_id_node = insp_param.find('.//sWindId')
                        if s_wind_id_node is not None and s_wind_id_node.text:
                            win_id_local = s_wind_id_node.text.strip()
                        else:
                            wnd_name_node = insp_param.find('.//wndName')
                            if wnd_name_node is not None and wnd_name_node.text:
                                nm = wnd_name_node.text.strip()
                                if nm.lower().startswith('window'):
                                    win_id_local = nm[6:]
                        if win_id_local is not None:
                            wp = {}
                            for tag in ('partAngle', 'dTeachRotate', 'dStdRotate', 'dRstAngle',
                                        'dTeachRangeAngle', 'dTeachRangeOffsetX', 'dTeachRangeOffsetY',
                                        'm_fOffsetDistance_T', 'dTeachShiftX', 'dTeachShiftY'):
                                n = insp_param.find(f'.//{tag}')
                                if n is not None and n.text:
                                    try:
                                        wp[tag] = float(n.text.strip())
                                    except ValueError:
                                        pass
                            if wp:
                                win_param_map[win_id_local] = wp
                        m_bok_node = insp_param.find('m_bOk')
                        if m_bok_node is not None and m_bok_node.text == '1':
                            if s_wind_id_node is not None and s_wind_id_node.text:
                                ok_set.add(s_wind_id_node.text.strip())
                            else:
                                wnd_name_node = insp_param.find('.//wndName')
                                if (wnd_name_node is not None and wnd_name_node.text
                                        and wnd_name_node.text.startswith('window')):
                                    ok_set.add(wnd_name_node.text.strip()[6:])
                    if ok_set:
                        resultdata_ok_windows[p_id] = ok_set
                    if win_param_map:
                        resultdata_window_params[p_id] = win_param_map
    except Exception as e:
        logging.error(f"提前读取 ResultData.xml 失败: {e}")

    container_nodes = root.findall('.//RawDataContainer') or root.findall('.//RAWDATACONTAINER')
    is_container_mode = bool(container_nodes)
    loop_nodes = container_nodes if is_container_mode else (root.findall('.//PartData') or root.findall('.//PARTDATA'))

    part_count = len(loop_nodes)
    logger.debug(f"开始复判单板: Board={board_code}, Job={program_name}, Lot={task_order}, 器件数={part_count}")

    total_win_checked = 0
    total_win_ok = 0
    ai_ok_window_ids = {}
    fully_ok_part_ids = set()
    shopfloor_components = []
    parent_map = {c: p for p in tree.iter() for c in p}
    nodes_to_remove = []

    # ResultData 只按 PartID 和窗口号回写。不同 FOV 共用 PartID 时不能互相放行。
    parts_to_review = []
    resolved_count = 0
    for node in loop_nodes:
        part = node
        if is_container_mode:
            part = node.find('.//PartData')
            if part is None:
                part = node.find('.//PARTDATA')
            if part is None:
                continue
        fields = {child.tag.lower(): (child.text or '').strip() for child in part}
        parts_to_review.append((node, part, fields))

    id_counts = Counter(fields.get('id') for _, _, fields in parts_to_review)
    for node, part, fields in parts_to_review:
        parent_id = fields.get('parentid')
        part_id = fields.get('id')
        if not parent_id or not part_id:
            continue
        if id_counts[part_id] > 1:
            logging.warning("[复判规则] PartID=%s 重复，无法唯一回写，保留设备结果", part_id)
            resultdata_ok_windows.pop(part_id, None)
            continue
        ref_id = fields.get('refid', '')
        part_code_from_xml = fields.get('partcode', '')
        package_name = fields.get('packagename', '')
        rule_trace = {}
        models = _match_rules(rules, ref_id, part_code_from_xml, package_name, trace=rule_trace)
        if not models:
            if collect and want_extra():
                try:
                    raw = []
                    _, name, _ = _load_part_image(folder_path, parent_id, part_id, ref_id, raw)
                    if raw:
                        collect_sample(raw=raw[0], ext=Path(name).suffix.lower(), kind='未匹配', model='未匹配',
                                       score=None, threshold=None, device='V2', job=program_name, lot=task_order,
                                       board=board_code, folder=os.path.basename(folder_path), part=f'{parent_id}@{part_id}',
                                       ref=ref_id, code=part_code_from_xml, package=package_name, defect='',window='')
                except Exception:
                    logging.exception('[样本] 跳过无法归档的未匹配器件')
            logger.debug("[复判规则] 跳过器件=%s@%s 位号=%s 料号=%s 封装=%s",
                         parent_id, part_id, ref_id, part_code_from_xml, package_name)
            continue

        xml_angle = _extract_xml_angle(part)
        img_for_dim = None
        part_checked = False
        part_algo_log = "Unknown"
        part_detection_details = []
        original = [] if collect else None
        sample_hash = None

        window_nodes = node.findall('.//WindowData') or node.findall('.//WINDOWDATA') or node.findall('.//windowdata')
        # 回写只按窗口号定位，重复或缺失的编号可能把禁判项一并清除。
        window_ids = [re.sub(r'^window', '', (w.findtext('ID') or w.findtext('Id') or w.findtext('id') or '').strip(),
                             flags=re.IGNORECASE) for w in window_nodes]
        if (not window_ids or len(set(window_ids)) != len(window_ids)
                or not all(window_ids)):
            logging.warning("[复判规则] 器件=%s@%s 窗口编号缺失或重复，保留 NG", parent_id, part_id)
            continue
        part_ok_windows = resultdata_ok_windows.get(part_id, set())

        part_is_fully_ok = True
        has_enabled_windows = False
        part_ai_rescued_count = 0
        part_window_count = 0
        skipped_windows = []
        used_algorithms = {}
        context = f"器件={parent_id}@{part_id} 位号={ref_id} 料号={part_code_from_xml} 封装={package_name}"

        for window, win_id in zip(window_nodes, window_ids):
            enable_node = None
            for e_tag in ['ENABLE', 'Enable', 'enable', 'IsEnable']:
                enable_node = window.find(e_tag)
                if enable_node is not None:
                    break
            if enable_node is None or not enable_node.text or enable_node.text.strip().lower() != 'true':
                continue

            has_enabled_windows = True
            is_native_ok = False
            window_ai_ok = False

            if win_id in part_ok_windows:
                is_native_ok = True
                window_ai_ok = True
            else:
                algo_nodes = (window.findall('.//AlgorithmData')
                              or window.findall('.//ALGORITHMDATA')
                              or window.findall('.//algorithmdata'))
                # ResultData 按窗口清除缺陷。一个窗口只要包含禁判项，就不能被其他算法放行。
                is_mount, mount_detail = _mount_property(window, part)
                routes = {}
                for algo_node in algo_nodes:
                    raw_type = get_text_ignore_case(algo_node, ['Type', 'TYPE', 'type'])
                    algo_type = re.sub(r'^type\s*', '', raw_type.strip().lower())
                    model, threshold = models.get(algo_type, (None, None))
                    session = yolo_obb_session if model == OBB_MODEL_NAME else sessions.get(model)
                    route = rule_trace.get(algo_type, "未命中该报错的白名单")
                    route = route.replace("采用第", "命中第", 1)
                    if not model:
                        reason = route
                    elif session is None:
                        reason = f"{route}，模型未加载"
                    elif algo_type == '0' and not is_mount:
                        reason = f"{route}，Type0 仅允许 Mount 窗口，{mount_detail}"
                    else:
                        reason = None
                    if reason:
                        logger.debug("[V2跳过] %s 窗口=%s Type%s | %s | 整个窗口保留 NG",
                                     context, win_id, algo_type, reason)
                        routes.clear()
                        break
                    routes[algo_type] = model, threshold

                if not routes:
                    skipped_windows.append(win_id)
                    if not algo_nodes:
                        logger.debug("[V2跳过] %s 窗口=%s | 缺少 AlgorithmData，保留 NG", context, win_id)
                    part_is_fully_ok = False
                    continue
                if img_for_dim is None:
                    image_path, image_name, img_for_dim = _load_part_image(folder_path, parent_id, part_id, ref_id, original)
                    if img_for_dim is None:
                        part_is_fully_ok = False
                        break
                total_win_checked += 1
                part_window_count += 1
                part_checked = True
                for algo_type, (model, threshold) in routes.items():
                    method = 'OBBAngle' if model == OBB_MODEL_NAME else 'CLS'
                    part_algo_log = f"Type{algo_type}{method}"
                    score = None
                    if method == 'OBBAngle':
                        cad, expected = _resolve_inspection_angles(
                            xml_angle, part_id, win_id, resultdata_window_params)
                        if expected is None:
                            is_ok = False
                            note = "no_expected_angle"
                        else:
                            tol = _resolve_angle_tolerance(part_id, win_id, resultdata_window_params)
                            is_ok, note = _check_obb_angle(img_for_dim, expected,
                                                           conf_thres=threshold,
                                                           tol_deg=tol)
                            if 'obb_bad_shape' in note:
                                logging.warning("[OBB] 器件=%s@%s 窗口=%s 原版输出格式不匹配，%s",
                                                parent_id, part_id, win_id, note)
                    elif collect:
                        score, note = cls_score(img_for_dim, sessions[model])
                        is_ok, note = decide_cls(score, note, threshold)
                    else:
                        is_ok, note = _check_cls(img_for_dim, threshold=threshold, cls_session=sessions[model])

                    route_note = rule_trace[algo_type]
                    used_algorithms[part_algo_log] = None
                    logger.debug("[复判选模] 板=%s %s 窗口=%s Type%s | %s | %s %s",
                                 os.path.basename(folder_path), context, win_id, algo_type, route_note,
                                 "OK" if is_ok else "NG", note)
                    if original:
                        kind = 'OBB' if method == 'OBBAngle' else ('CLS' if score is not None else '失败')
                        sample_hash = collect_sample(
                            model=model, score=score, threshold=threshold, device='V2', job=program_name,
                            board=board_code, folder=os.path.basename(folder_path), part=f'{parent_id}@{part_id}',
                            ref=ref_id, code=part_code_from_xml, package=package_name, defect=f'Type{algo_type}',
                            window=win_id, digest=sample_hash, raw=original[0], lot=task_order,
                            kind=kind, smart=collect == 2, result='OK' if is_ok else 'NG',
                            note=(f"{note},cad={cad},exp={expected}" if kind == 'OBB' else note) + f" | {route_note}",
                            ext=os.path.splitext(image_name)[1].lower())
                    part_detection_details.append(
                        f"{model} threshold={threshold}:T{algo_type}{method}[win{win_id}]:{note};res={'OK' if is_ok else 'NG'}")
                    if is_ok:
                        window_ai_ok = True
                        break

            if window_ai_ok:
                if not is_native_ok:
                    if part_id not in ai_ok_window_ids:
                        ai_ok_window_ids[part_id] = set()
                    ai_ok_window_ids[part_id].add(win_id)
                    total_win_ok += 1
                    part_ai_rescued_count += 1
            else:
                part_is_fully_ok = False

        if has_enabled_windows and part_is_fully_ok:
            resolved_count += 1
            if part_ai_rescued_count > 0:
                fully_ok_part_ids.add(part_id)
                if node in parent_map:
                    nodes_to_remove.append((parent_map[node], node))
                sf_info = resultdata_part_info.get(part_id, {})
                sf_defect_code = sf_info.get('defect_code', 'Unknown')
                sf_part_code = sf_info.get('part_code', part_code_from_xml if part_code_from_xml != "Unknown" else "Unknown")
                sf_ref_id = sf_info.get('ref_id', ref_id if ref_id != "Unknown" else "Unknown")
                sf_window_num = str(len(window_nodes))
                rel_folder_path = os.path.relpath(folder_path, src_base)
                dst_image_path = os.path.abspath(os.path.join(dst_base, rel_folder_path, image_name)).replace('\\', '/')
                shopfloor_components.append({
                    'Model': package_name, 'PartNumber': sf_part_code,
                    'MachineFaultInfo': sf_defect_code, 'WindowNum': sf_window_num,
                    'Name': sf_ref_id, 'ImagePath': dst_image_path,
                })

        if part_checked:
            part_final_check = "AIOK" if part_is_fully_ok else "AING"
            part_final_res = "OK" if part_is_fully_ok else "NG"
            safe_ref_id = ref_id.replace('@', '_').replace('/', '_') if ref_id and ref_id != "Unknown" else part_id.replace('@', '_').replace('/', '_')
            safe_part_code = part_code_from_xml.replace('@', '_').replace('/', '_') if part_code_from_xml and part_code_from_xml != "Unknown" else "Unknown"
            original_base_name = os.path.splitext(image_name)[0]
            detection_info_str = " | ".join(part_detection_details) if part_detection_details else ""
            detection_info_str += f" | windows={part_window_count} passed={part_ai_rescued_count}"
            actual_filename = None
            if collect in (1, 2):
                dest_collect_folder = okPath if part_final_check == "AIOK" else ngPath
                actual_filename = copy_image_with_suffix(
                    image_path, dest_collect_folder, part_algo_log, part_final_res,
                    device_code=f"{safe_part_code}_{safe_ref_id}", ref_id=ref_id,
                    raw=original[0] if original else None)
            if actual_filename:
                image_name_for_csv = actual_filename
            else:
                image_name_for_csv = f"{original_base_name}_{safe_part_code}_{safe_ref_id}_{part_algo_log}_{part_final_res}.jpg"
            write_to_history(task_order, program_name, board_code, image_name_for_csv,
                             part_algo_log, part_final_res, detection_info_str)
            skipped = f"  跳过窗口={','.join(skipped_windows)}（保留NG）" if skipped_windows else ""
            logger.info("[V2] %s  %s  位号=%s  算法=%s  实判%d窗  通过%d窗  未过%d窗%s  板=%s",
                        image_name, part_final_res, ref_id, "、".join(used_algorithms),
                        part_window_count, part_ai_rescued_count, part_window_count - part_ai_rescued_count,
                        skipped, board_code)
            publish(image_path, part_final_check, img_for_dim)

    logger.debug(f"单板 {board_code} 复判完成：共检查支持的NG窗口 {total_win_checked} 个，AI 复判为 OK 的窗口 {total_win_ok} 个")

    if not ai_ok_window_ids:
        logger.debug("[复判规则] 本板无 AI 放行窗口，保留原始 NG 文件")
        return False

    deleted_part_count = 0
    for parent, child in nodes_to_remove:
        try:
            parent.remove(child)
            tag_lower = child.tag.lower()
            if tag_lower in ['rawdatacontainer', 'partdata']:
                deleted_part_count += 1
        except ValueError:
            pass

    if deleted_part_count > 0 and root.text:
        root.text = re.sub(
            r'(Part\s*:\s*)(\d+)',
            lambda m: f"{m.group(1)}{max(0, int(m.group(2)) - deleted_part_count)}",
            root.text, flags=re.IGNORECASE)

    if ai_ok_window_ids or fully_ok_part_ids:
        try:
            parts = Path(folder_path).parts
            if 'Image' in parts:
                idx = parts.index('Image')
                new_parts = list(parts)
                new_parts[idx] = 'TempInspResult'
                resultdata_xml_path = Path(*new_parts) / "ResultData.xml"
                if resultdata_xml_path.exists():
                    update_resultdata_xml(str(resultdata_xml_path), ai_ok_window_ids, fully_ok_part_ids)
                else:
                    logging.warning(f"  --> [ResultData] 未找到: {resultdata_xml_path}")
        except Exception as e:
            logging.error(f"  --> [ResultData] 同步异常: {e}")

    # 跳过的器件仍为 NG，不能仅凭 ResultData 中的旧 OK 标志清空整板。
    if resolved_count == part_count:
        if root.text and "machine result" in root.text.lower():
            new_header = re.sub(r'(machine result\s*:\s*)NG', r'\g<1>OK', root.text, flags=re.IGNORECASE)
            ok_content = f"<total>\n{new_header.strip()}\n</total>"
        else:
            inspect_time = datetime.now().strftime('%Y%m%d%H%M%S')
            ok_content = (
                f"<total>\n"
                f"Board Part Count  Part : {part_count};PCB SIZE : X 265 Y 240;Group : HUAWEI;"
                f"Job name : {program_name};Lot no : {task_order};Inspection Time : {inspect_time};"
                f"machine name : ;machine result : OK;"
                f"Board Full image path : \\\\172.16.145.219\\WholeImageB\\SMT27\\Post-AOI00460\\{task_order}\\{program_name.replace(' / ', '_')}_{board_code}_{inspect_time}.jpg;"
                f"Barcode Result : {board_code};\n"
                f"</total>"
            )
        try:
            timestamp_str = os.path.basename(folder_path)
            if len(timestamp_str) == 14 and timestamp_str.isdigit():
                dt = datetime.strptime(timestamp_str, "%Y%m%d%H%M%S")
                begin_time = dt.strftime("%Y/%m/%d %H:%M:%S")
                end_time = (dt + timedelta(seconds=4)).strftime("%Y-%m-%d %H:%M:%S")
            else:
                begin_time = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            m_name = info_dict.get('machine name', '')
            sf_filepath, _ = _write_shopfloor_xml(
                shopfloor_dir=shopfloor_dir, board_code=board_code,
                timestamp_str=timestamp_str, raw_path=raw_path,
                begin_time=begin_time, end_time=end_time,
                test_component=part_count_from_xml, task_order=task_order,
                program_name=program_name, m_name=m_name,
                components=shopfloor_components, suffix='')
            logger.debug(f"  --> [ShopFloor看板] 复判全OK板追踪XML生成成功: {sf_filepath}")
        except Exception as e:
            logging.error(f"  --> [ShopFloor看板] 生成追踪XML报告时异常: {e}")
        sync_and_move_board_packages.ok_xml_content = ok_content
        return True
    else:
        tmp_xml = xml_path + f".tmp_{uuid.uuid4().hex[:8]}"
        try:
            tree.write(tmp_xml, encoding='utf-8', xml_declaration=True)
            if FS.replace(tmp_xml, xml_path):
                logger.debug("已将复判通过的局部窗口状态进行修改或清理")
        except Exception as e:
            FileOpLogger.log("XML覆写失败", src=xml_path, result=str(e), level=logging.WARNING)
            try:
                os.remove(tmp_xml)
            except Exception:
                pass

        if shopfloor_components:
            try:
                timestamp_str = os.path.basename(folder_path)
                if len(timestamp_str) == 14 and timestamp_str.isdigit():
                    dt = datetime.strptime(timestamp_str, "%Y%m%d%H%M%S")
                    begin_time = dt.strftime("%Y/%m/%d %H:%M:%S")
                    end_time = (dt + timedelta(seconds=4)).strftime("%Y-%m-%d %H:%M:%S")
                else:
                    begin_time = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                m_name = info_dict.get('machine name', '')
                part_filepath, _ = _write_shopfloor_xml(
                    shopfloor_dir=shopfloor_dir, board_code=board_code,
                    timestamp_str=timestamp_str, raw_path=raw_path,
                    begin_time=begin_time, end_time=end_time,
                    test_component=len(shopfloor_components),
                    task_order=task_order, program_name=program_name,
                    m_name=m_name, components=shopfloor_components, suffix='-part')
                logger.debug(f"  --> [ShopFloor看板] 局部复判OK器件追踪XML(-part)生成成功: {part_filepath}")
            except Exception as e:
                logging.error(f"  --> [ShopFloor看板] 生成 -part 追踪XML时异常: {e}")
    return False


# ================= 安全复制/删除 =================
def safe_copy_file(src, dst, max_retries=3, retry_delay=0.2):
    for attempt in range(max_retries):
        if FS.copy2(src, dst):
            if attempt > 0:
                FileOpLogger.log("复制重试成功", src=src, dst=dst, extra=f"第{attempt+1}次")
            return True
        if attempt < max_retries - 1:
            time.sleep(retry_delay)
    FileOpLogger.log("复制最终失败", src=src, dst=dst,
                     result=f"重试{max_retries}次仍失败", level=logging.WARNING)
    return False


def safe_copytree_with_retry(src_dir, dst_dir, max_retries=3, retry_delay=0.2):
    FS.makedirs(dst_dir)
    failed = 0
    copied = 0
    for root, _, files in os.walk(src_dir):
        rel_path = os.path.relpath(root, src_dir)
        target_dir = os.path.join(dst_dir, rel_path) if rel_path != '.' else dst_dir
        FS.makedirs(target_dir)
        for file in files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(target_dir, file)
            if safe_copy_file(src_file, dst_file, max_retries, retry_delay):
                copied += 1
            else:
                failed += 1
    FileOpLogger.log("目录复制汇总", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 失败={failed}")
    return failed == 0


def safe_copytree_with_normalize(src_dir, dst_dir, max_retries=3, retry_delay=0.2):
    FS.makedirs(dst_dir)
    failed_files = []
    copied = 0
    skipped = 0
    for root, _, files in os.walk(src_dir):
        rel_path = os.path.relpath(root, src_dir)
        target_dir = os.path.join(dst_dir, rel_path) if rel_path != '.' else dst_dir
        FS.makedirs(target_dir)
        for file in files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(target_dir, file)
            try:
                if os.path.exists(dst_file):
                    s_md5 = _file_md5(src_file)
                    d_md5 = _file_md5(dst_file)
                    if s_md5 and d_md5 and s_md5 == d_md5:
                        skipped += 1
                        continue
            except Exception:
                pass
            if safe_copy_file(src_file, dst_file, max_retries, retry_delay):
                copied += 1
            else:
                failed_files.append(file if rel_path == '.' else f"{rel_path}/{file}")
    FileOpLogger.log("目录复制汇总", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 跳过={skipped}, 失败={len(failed_files)}")
    return (len(failed_files) == 0, failed_files)


def remove_with_retry(path, max_retries=3, retry_delay=0.2):
    for attempt in range(max_retries):
        try:
            if os.path.isfile(path):
                os.remove(path)
                FileOpLogger.log("删除文件", src=path)
                return True
            elif os.path.isdir(path) and not os.listdir(path):
                os.rmdir(path)
                FileOpLogger.log("删除空目录", src=path)
                return True
            else:
                return False
        except Exception as e:
            if attempt < max_retries - 1:
                FileOpLogger.log("删除重试", src=path,
                                 result=f"第{attempt+1}次:{e}", level=logging.WARNING)
                time.sleep(retry_delay)
            else:
                FileOpLogger.log("删除最终失败", src=path,
                                 result=f"重试{max_retries}次:{e}", level=logging.WARNING)
    return False


def _safe_remove_tree(path, max_retries=3, retry_delay=0.6):
    if not os.path.exists(path):
        return True
    for attempt in range(max_retries):
        try:
            shutil.rmtree(path)
            FileOpLogger.log("删除ResultData目录", src=path)
            return True
        except OSError as e:
            winerr = getattr(e, 'winerror', None)
            if attempt < max_retries - 1:
                FileOpLogger.log("删除ResultData重试", src=path,
                                 result=f"第{attempt+1}次 winerror={winerr}",
                                 level=logging.WARNING)
                time.sleep(retry_delay)
            else:
                FileOpLogger.log("删除ResultData最终失败", src=path,
                                 result=f"重试{max_retries}次 winerror={winerr}",
                                 level=logging.WARNING)
                try:
                    shutil.rmtree(path, ignore_errors=True)
                except Exception:
                    pass
                return False
        except Exception as e:
            FileOpLogger.log("删除ResultData异常", src=path,
                             result=str(e), level=logging.WARNING)
            return False
    return False


# ================= sync_and_move_board_packages =================
def sync_and_move_board_packages(root_dir, src_base, dst_base, is_now_all_ok=False, delete_source=True):
    rel_path = os.path.relpath(root_dir, src_base)
    paths_to_sync = [rel_path]
    temp_rel = rel_path.replace("Image", "TempInspResult", 1)
    if os.path.exists(os.path.join(src_base, temp_rel)):
        # 协同数据成功复制后再处理可能清源的 Image。
        paths_to_sync.insert(0, temp_rel)

    all_source_cleaned = True

    for rel in paths_to_sync:
        src_path = os.path.normpath(os.path.join(src_base, rel))
        target_dir = os.path.normpath(os.path.join(dst_base, rel))

        if not os.path.exists(src_path):
            FileOpLogger.log("源路径暂不可用，保留记录", src=src_path, level=logging.WARNING)
            return False

        is_image_path = rel.startswith("Image")

        if is_image_path and os.path.isdir(target_dir):
            if _check_dst_has_board_marker(target_dir):
                complete, missing = _check_board_complete(src_path, target_dir)
                if complete:
                    FileOpLogger.log("防重复：维修站已完整，仅清源", src=src_path, dst=target_dir)
                    if delete_source:
                        if not _clean_source_board(src_path):
                            all_source_cleaned = False
                        src_temp = os.path.normpath(os.path.join(src_base, rel.replace("Image", "TempInspResult", 1)))
                        if os.path.exists(src_temp):
                            if not _clean_source_board(src_temp):
                                all_source_cleaned = False
                    continue
                else:
                    FileOpLogger.log("维修站有标记但内容需更新", src=src_path, dst=target_dir,
                                     extra=f"差异{len(missing)}项, 示例={missing[:3]}", level=logging.WARNING)

        # 仅 Image 需要在清源前比较目录签名，避免额外遍历共享盘上的协同数据。
        sig_before = _folder_sig(src_path) if is_image_path and os.path.isdir(src_path) else None
        try:
            FS.makedirs(os.path.dirname(target_dir))
            if os.path.isdir(src_path):
                copy_ok, copy_missing = safe_copytree_with_normalize(src_path, target_dir)
            else:
                copy_ok = safe_copy_file(src_path, target_dir)
                copy_missing = [] if copy_ok else [os.path.basename(src_path)]

            if is_now_all_ok and is_image_path:
                ng_xml_path = os.path.join(target_dir, "Total result NG.xml")
                if os.path.exists(ng_xml_path):
                    remove_with_retry(ng_xml_path)
                ok_xml_file_path = os.path.join(target_dir, "Total result OK.xml")
                content = getattr(sync_and_move_board_packages, 'ok_xml_content', '')
                FS.makedirs(target_dir)
                FS.write_text(ok_xml_file_path, content, encoding='utf-8')
                logger.debug(f"AI 成功将当前单板包转为 OK 板格式同步至维修站: {target_dir}")
            else:
                FileOpLogger.log("协同数据复制同步至维修站", src=src_path, dst=target_dir)

            if not copy_ok:
                FileOpLogger.log("复制不完整保留源", src=src_path, dst=target_dir,
                                 result=f"缺{len(copy_missing)}个", extra=str(copy_missing[:3]),
                                 level=logging.WARNING)
                return False

            if sig_before is not None:
                sig_after = _folder_sig(src_path)
                if sig_after != sig_before:
                    FileOpLogger.log("Race防护：源目录复制期间被修改，本轮不清理",
                                     src=src_path, extra=f"before={sig_before}, after={sig_after}",
                                     level=logging.WARNING)
                    all_source_cleaned = False
                    continue

            if delete_source and is_image_path:
                if not _clean_source_board(src_path):
                    all_source_cleaned = False

        except Exception as e:
            FileOpLogger.log("协同包转移失败", src=src_path, dst=target_dir,
                             result=str(e), level=logging.WARNING)
            return False

    return all_source_cleaned


# ================= NGBuffer 读写 =================
def _is_access_conflict(exc):
    return isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)


# 同一路径持续占用时只定期提醒，其他尝试仍记录到 DEBUG。
_retry_warnings = {}
_retry_warning_lock = threading.Lock()


def _retry_warning(stage, path, exc):
    key = (stage, os.fspath(path))
    now = time.monotonic()
    with _retry_warning_lock:
        warn = now >= _retry_warnings.get(key, 0)
        if warn:
            if len(_retry_warnings) >= 128:
                _retry_warnings.pop(next(iter(_retry_warnings)))
            _retry_warnings[key] = now + 30
    logger.log(logging.WARNING if warn else logging.DEBUG,
               "[%s] 暂时无法访问 %s，将自动重试 %s", stage, path, exc)


def _buffer_error(exc):
    code = getattr(exc, 'winerror', None)
    if code in (32, 33):
        return f"共享冲突或文件锁，{exc}"
    if code == 5 or isinstance(exc, PermissionError):
        return f"访问被拒绝，若持续发生请检查共享和 NTFS 权限、文件占用及只读属性，{exc}"
    return str(exc)


def _shared_buffer_opener(path, flags):
    # 普通 Windows open 不共享删除权限，轮询读句柄可能阻止设备或本进程替换 CSV。
    import _winapi
    import msvcrt
    generic_read, share_read_write_delete, open_existing = 0x80000000, 7, 3
    handle = _winapi.CreateFile(os.fsdecode(path), generic_read, share_read_write_delete,
                                0, open_existing, 0, 0)
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def _read_buffer_once(path):
    try:
        with open(path, 'rb', opener=_shared_buffer_opener if os.name == 'nt' else None) as f:
            return f.read()
    except FileNotFoundError:
        return None


def _read_bytes(path):
    # 短暂占用最多额外等待 350ms。权限错误绝不能被当成空队列。
    for delay in (0.05, 0.1, 0.2, None):
        try:
            return _read_buffer_once(path)
        except OSError as exc:
            if delay is None or not _is_access_conflict(exc):
                raise
            _retry_warning("NGBuffer读取", path, exc)
            time.sleep(delay)


def _parse_buffer(data):
    if not data:
        return []
    try:
        lines = data.decode('utf-8-sig').splitlines()
    except UnicodeDecodeError:
        lines = data.decode('gbk').splitlines()
    if not lines or ',' not in lines[0] or lines[0].split(',')[0].strip().isdigit():
        raise ValueError("NGBuffer 表头不完整")
    records = []
    for line in lines[1:]:
        if not line.strip():
            continue
        key, sep, bp = line.partition(', ')
        if not sep or not key.strip() or not bp.strip():
            raise ValueError("NGBuffer 记录不完整")
        records.append((key.strip(), bp.strip()))
    return records


def parse_ngbuffer_record(record_tuple):
    try:
        bp = record_tuple[1]
        m = re.match(r'(\d{14})', bp)
        if m:
            return m.group(1)
        return None
    except Exception as e:
        logging.error(f"解析 NGBuffer 记录出错: {e}")
    return None


def sync_non_board_files(directory, resPath):
    try:
        for item in os.listdir(directory):
            if item in ('Image', 'ResultData', 'TempInspResult'):
                continue
            src_item = os.path.join(directory, item)
            dst_item = os.path.join(resPath, item)
            if os.path.exists(dst_item):
                logger.debug(f"目标已存在，跳过同步: {dst_item}")
                continue
            if os.path.isdir(src_item):
                if safe_copytree_with_retry(src_item, dst_item):
                    logger.debug(f"根目录文件夹同步成功: {src_item} -> {dst_item}")
                else:
                    logging.error(f"根目录文件夹同步失败: {src_item}")
            elif os.path.isfile(src_item):
                if safe_copy_file(src_item, dst_item):
                    logger.debug(f"根目录文件同步成功: {src_item} -> {dst_item}")
                else:
                    logging.error(f"根目录文件同步失败: {src_item}")
    except Exception as e:
        logging.error(f"同步非板文件时发生错误: {e}")


def sync_resultdata_for_board(timestamp, directory, resPath):
    src = os.path.join(directory, 'ResultData', timestamp)
    waited = 0
    while not os.path.isdir(src) and waited < 5:
        time.sleep(1)
        waited += 1
    if not os.path.isdir(src):
        logging.warning(f"ResultData 源目录不存在或超时未生成: {src}")
        return
    dst = os.path.join(resPath, 'ResultData', timestamp)
    FileOpLogger.log("同步ResultData", src=src, dst=dst)
    if safe_copytree_with_retry(src, dst):
        time.sleep(0.3)
        _safe_remove_tree(src)


def _write_buffer(path, records, expected):
    text = "Key, Board path\n" + ''.join(f"{k}, {bp}\n" for k, bp in records)
    return _atomic_write_text(path, text, expected)


def _save_json_atomic(path, data):
    temp = path + '.tmp'
    with open(temp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def _deliver_batch(buffer_src, buffer_dst, batch, journal):
    items = batch['items']
    if not batch['delivered']:
        FS.makedirs(os.path.dirname(buffer_dst))
        original = _read_bytes(buffer_dst)
        target = _parse_buffer(original)
        paths = {bp for _, bp in target}
        next_key = max((int(k) for k, _ in target if k.isdecimal()), default=-1) + 1
        added = 0
        for (_, bp), is_ok in items:
            if is_ok:
                if '@NG@' in bp:
                    bp = bp.replace('@NG@', '@OK@')
                elif '@OK@' not in bp:
                    bp += '@OK@'
            if bp not in paths:
                target.append((str(next_key), bp))
                next_key += 1
                paths.add(bp)
                added += 1
        if added and not _write_buffer(buffer_dst, target, original):
            return False
        _save_json_atomic(journal, dict(batch, delivered=True))
        batch['delivered'] = True
        FileOpLogger.log("NGBuffer追加目标", dst=buffer_dst, extra=f"新增{added}条, 总{len(target)}条")

    # 目标已提交，后续只重试源文件，防止维修站取走记录后再被重复追加。
    original = _read_bytes(buffer_src)
    if not original:
        raise OSError(f"源队列暂时为空或不可用: {buffer_src}")
    source = _parse_buffer(original)
    remove = {tuple(rec) for rec, _ in items}
    remaining = [rec for rec in source if rec not in remove]
    if remaining != source and not _write_buffer(buffer_src, remaining, original):
        return False
    verified = _read_bytes(buffer_src)
    if not verified:
        return False
    records = _parse_buffer(verified)
    if remove.intersection(records) or not set(remaining).issubset(records):
        logging.warning("[NGBuffer] 源回写校验失败，保留待提交批次")
        return False
    _mark_ngbuffer_consumed(remove, buffer_src)
    os.remove(journal)
    FileOpLogger.log("NGBuffer移除记录", src=buffer_src,
                     extra=f"移除{len(remove)}条, 剩余{len(records)}条")
    return True


def _is_timestamp(name):
    return len(name) == 14 and name.isdigit()


def _subdirs(path):
    try:
        with os.scandir(path) as entries:
            return [e for e in entries if e.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return []  # 搬运过程中目录可能被移除
    except OSError as e:
        logging.warning("[扫描] 列目录失败 %s: %s", path, e)
        return []


def _scan_image_root_manual(image_root, cache=None):
    # 每轮仍检查单板标记。仅复用未变化的父目录列表，每 30 秒强制刷新。
    seen = set()

    def children(path):
        if cache is None:
            return _subdirs(path)
        seen.add(path)
        try:
            stamp = os.stat(path).st_mtime_ns
        except OSError:
            cache.pop(path, None)
            return _subdirs(path)
        if path not in cache or cache[path][0] != stamp:
            cache[path] = stamp, _subdirs(path)
        return cache[path][1]

    boards = []
    for group in children(image_root):
        for product in children(group.path):
            for child in children(product.path):
                if _is_timestamp(child.name):
                    boards.append((child.name, child.path))
                    continue
                for board in children(child.path):
                    if _is_timestamp(board.name):
                        boards.append((board.name, board.path))
    if cache is not None:
        for path in cache.keys() - seen:
            del cache[path]
    return sorted(boards)


def _move_orphan_board(src_dir, dst_dir):
    if not os.path.isdir(src_dir):
        return True
    FS.makedirs(dst_dir)
    copied = skipped = failed = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        dst_root = os.path.join(dst_dir, rel) if rel != '.' else dst_dir
        FS.makedirs(dst_root)
        for f in files:
            src_f = os.path.join(root, f)
            dst_f = os.path.join(dst_root, f)
            if os.path.exists(dst_f):
                try:
                    if os.path.getsize(src_f) == os.path.getsize(dst_f):
                        skipped += 1
                        continue
                except Exception:
                    pass
                base, ext = os.path.splitext(f)
                dst_f = os.path.join(dst_root, f"{base}_orphan{ext}")
                FileOpLogger.log("孤儿板改名避免覆盖", src=src_f, dst=dst_f)
            if FS.copy2(src_f, dst_f):
                copied += 1
            else:
                failed += 1
    FileOpLogger.log("孤儿板搬运汇总", src=src_dir, dst=dst_dir,
                     extra=f"复制={copied}, 跳过={skipped}, 失败={failed}")
    if failed > 0:
        FileOpLogger.log("孤儿板保留源", src=src_dir, result=f"{failed}个失败", level=logging.WARNING)
        return False
    return _clean_source_board(src_dir)


POLL_SECONDS = 0.5
HEARTBEAT_SECONDS = 10


class _Monitor:
    """只读线程发现变化，单一工作线程负责所有板件操作和回写。"""
    def __init__(self, buffer_src, image_root):
        self.buffer_src = buffer_src
        self.image_root = image_root
        self.worker = _Stage('处理')
        self.reader = _Stage('监控')
        self.scanner = _Stage('维护')
        self.stop = threading.Event()
        self.refresh = threading.Event()
        self.request = threading.Event()
        self.samples = queue.Queue(maxsize=1)
        self.candidates = queue.Queue(maxsize=1)
        self.buffer_ts = set()
        self.threads = []

    def __enter__(self):
        for fn in (self._heartbeat, self._watch_buffer, self._scan_boards):
            thread = threading.Thread(target=fn, name=fn.__name__, daemon=True)
            thread.start()
            self.threads.append(thread)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.refresh.set()
        for thread in self.threads:
            thread.join(timeout=1)

    def _heartbeat(self):
        log_heartbeat(self.stop, (self.reader, self.worker, self.scanner), HEARTBEAT_SECONDS)

    def next_records(self, immediate=False):
        # 仅接收请求发出后开始读取的快照，避免搬运期间排队的旧记录。
        self.worker.set('等待NGBuffer')
        self.request.set()
        if immediate:
            self.refresh.set()
        while True:
            try:
                return self.samples.get(timeout=1)
            except queue.Empty:
                if not all(thread.is_alive() for thread in self.threads):
                    raise RuntimeError("监控线程意外退出")

    def _watch_buffer(self):
        previous = None
        seen = set()
        last_error = None
        while not self.stop.is_set():
            requested = self.request.is_set()
            self.reader.set('读取NGBuffer')
            try:
                data = _read_bytes(self.buffer_src)
                if data is None:
                    # 允许只产出原生 OK 板的设备尚未创建队列。
                    os.stat(os.path.dirname(self.image_root))
                records = _parse_buffer(data)
                if data != previous:
                    first = parse_ngbuffer_record(records[0]) if records else '-'
                    logger.debug("[NGBuffer监控] 当前%d条 首板=%s", len(records), first)
                    previous = data
                self.buffer_ts = {parse_ngbuffer_record(r) for r in records}
                # 两次采样都存在的完整记录才可处理。设备持续追加时，已稳定的行可先出队。
                stable = [r for r in records if r in seen]
                seen = set(records)
                if requested and (not records or stable):
                    self.request.clear()
                    self.samples.put(stable)
                if last_error is not None:
                    logger.info("[NGBuffer监控] 读取恢复 %s", self.buffer_src)
                last_error = None
            except (OSError, ValueError) as exc:
                seen.clear()
                if str(exc) != last_error:
                    logging.warning("[NGBuffer监控] 暂停取板，读取失败 %s: %s", self.buffer_src, _buffer_error(exc))
                    last_error = str(exc)
            finally:
                self.reader.set('空闲')
            self.refresh.wait(POLL_SECONDS)
            self.refresh.clear()

    def _scan_boards(self):
        global _board_index
        lower_scan_priority()
        cache = {}
        next_full = 0
        next_backlog = next_residual = 0
        next_diag = time.monotonic() + 300
        while not self.stop.is_set():
            try:
                self.scanner.set('枚举Image')
                started = time.monotonic()
                if started >= next_full:
                    cache.clear()
                    next_full = started + 30
                boards = _scan_image_root_manual(self.image_root, cache)
                _board_index = {(self.image_root, ts): path for ts, path in boards}
                now = time.monotonic()
                residual_due = now >= next_residual
                diag_due = now >= next_diag
                self.scanner.set('检查单板标记')
                ready = []
                residual = []
                pending = 0
                for ts, path in boards:
                    if self.stop.is_set():
                        return
                    try:
                        # 常规扫描只查 OK 标记。到期才查询 NG 和年龄，不枚举图片文件。
                        if ts in self.buffer_ts and now < next_backlog:
                            continue
                        has_ok = os.path.isfile(os.path.join(path, 'Total result OK.xml'))
                        if not has_ok and not (residual_due or diag_due or now >= next_backlog):
                            continue
                        has_ng = not has_ok and os.path.isfile(os.path.join(path, 'Total result NG.xml'))
                        if has_ok or has_ng:
                            pending += 1
                        if ts in self.buffer_ts:
                            continue
                        if has_ok:
                            ready.append(('原生OK', ts, path))
                        elif residual_due or diag_due:
                            age = time.time() - os.path.getmtime(path)
                            if diag_due and not has_ng and age >= 300:
                                logging.warning("[孤儿诊断] ts=%s 年龄=%.1f分钟", ts, age / 60)
                            threshold = RESIDUAL_MIN_AGE_SECONDS if has_ng else ORPHAN_MIN_AGE_SECONDS
                            if residual_due and age >= threshold:
                                residual.append(('残留' if has_ng else '孤儿', ts, path))
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        logging.warning("[扫描] %s: %s", path, exc)
                # 完整扫描只保留一份待处理清单，避免积压过期副本。
                finished = time.monotonic()
                if now >= next_backlog:
                    if pending >= 50:
                        logging.warning("[积压告警] Image 目录中待处理板子 %d 个", pending)
                    next_backlog = finished + 30
                if diag_due:
                    next_diag = finished + 300
                if self.candidates.empty() and (ready or residual):
                    self.candidates.put(ready + residual)
                if residual_due:
                    next_residual = finished + 60
            except Exception as exc:
                if _is_access_conflict(exc):
                    _retry_warning("扫描", self.image_root, exc)
                else:
                    logging.exception("[扫描] Image 后台扫描异常")
            finally:
                self.scanner.set('空闲')
            self.stop.wait(3)


def _handle_candidate(candidate, directory, resPath, buffer_src, lag):
    kind, ts, path = candidate
    if not os.path.isdir(path):
        return
    image_root = os.path.join(directory, 'Image')
    rel = os.path.relpath(path, image_root)
    dst = os.path.join(resPath, 'Image', rel)
    temp = os.path.join(directory, 'TempInspResult', rel)
    with board_context(ts, stage=kind):
        if kind == '原生OK':
            wait_io_for_path(path, lag)
        elif not wait_io_for_path(path, lag, require_stable=True):
            return
        # 后台清单可能已过期，搬运前复核队列、标记和静置时间。
        with os.scandir(path) as entries:
            names = {os.path.normcase(entry.name) for entry in entries if entry.is_file()}
        has_ok = os.path.normcase('Total result OK.xml') in names
        has_ng = os.path.normcase('Total result NG.xml') in names
        if kind == '原生OK':
            if not has_ok:
                return
        else:
            threshold = RESIDUAL_MIN_AGE_SECONDS if has_ng else ORPHAN_MIN_AGE_SECONDS
            if has_ok or has_ng != (kind == '残留') or time.time() - os.path.getmtime(path) < threshold:
                return
            if not has_ng and not any(files for _, _, files in os.walk(path)):
                return
        try:
            data = _read_bytes(buffer_src)
        except OSError as exc:
            if not _is_access_conflict(exc):
                raise
            # 无法确认是否仍在队列中，留给下一轮扫描，不能当成孤儿板搬走。
            _retry_warning("NGBuffer搬运前复查", buffer_src, exc)
            return
        if any(parse_ngbuffer_record(r) == ts for r in _parse_buffer(data)):
            return
        logger.debug("[%s] 搬运 %s", kind, path)
        if kind == '孤儿':
            cleaned = _move_orphan_board(path, dst)
        else:
            cleaned = sync_and_move_board_packages(path, directory, resPath,
                                                   is_now_all_ok=False, delete_source=True)
        if not cleaned:
            return
        if os.path.exists(temp):
            if kind == '孤儿':
                target = os.path.join(resPath, 'TempInspResult', rel)
                if not safe_copytree_with_retry(temp, target):
                    return
            _clean_source_board(temp)
        sync_resultdata_for_board(ts, directory, resPath)
        if kind == '原生OK':
            _mark_ok_board_handled(ts)


# ======================================================================
# 主循环
# ======================================================================
def process_all_files(check, directory, resPath):
    try:
        if getattr(sys, 'frozen', False):
            os.chdir(os.path.dirname(sys.executable))
        else:
            os.chdir(os.path.dirname(os.path.abspath(__file__)))
    except Exception as e:
        logging.warning(f"切换工作目录失败: {e}")

    try:
        logger.debug(f"[诊断] 运行账号: {getpass.getuser()}@{socket.gethostname()}")
    except Exception:
        pass
    logger.debug(f"[诊断] cwd={os.getcwd()}")
    logger.debug(f"[诊断] directory={repr(directory)}")
    logger.debug(f"[诊断] resPath={repr(resPath)}")
    logger.debug(
        f"[诊断] 残留扫描阈值: OK.xml/NG.xml残留板={RESIDUAL_MIN_AGE_SECONDS}s "
        f"({RESIDUAL_MIN_AGE_SECONDS/60:.0f}分钟), "
        f"孤儿板={ORPHAN_MIN_AGE_SECONDS}s ({ORPHAN_MIN_AGE_SECONDS/60:.0f}分钟), "
        f"MAX_NG_PER_BATCH={MAX_NG_PER_BATCH}"
    )
    logger.debug(f"========================================")
    logger.debug(f"开始监控，设备源路径（directory）: {directory}")
    logger.debug(f"维修站目标路径（resPath）: {resPath}")
    logger.debug(f"========================================")

    parent_dir = os.path.dirname(directory) if os.path.dirname(directory) else '.'
    historyPath = os.path.join(parent_dir, 'history')
    okPath = os.path.join(historyPath, 'OK')
    ngPath = os.path.join(historyPath, 'NG')

    buffer_src = os.path.join(directory, 'TempInspResult', 'NGBufferDataList.csv')
    buffer_dst = os.path.join(resPath, 'TempInspResult', 'NGBufferDataList.csv')
    if os.path.normcase(os.path.abspath(buffer_src)) == os.path.normcase(os.path.abspath(buffer_dst)):
        raise ValueError("NGBuffer 源和目标不能相同")
    logger.debug("[诊断] 网络路径=%s，NGBuffer轮询间隔=%.1fs", _is_network_path(directory), POLL_SECONDS)
    review_models = ReviewModels(RULES_PATH, yolo_obb_session)
    review_models.refresh(startup=True)
    with _Monitor(buffer_src, os.path.join(directory, 'Image')) as monitor:
        monitor.worker.set('初始化历史目录及非板文件')
        while check:
            try:
                os.makedirs(okPath, exist_ok=True)
                os.makedirs(ngPath, exist_ok=True)
                break
            except OSError as exc:
                if _is_access_conflict(exc):
                    _retry_warning("启动", exc.filename or directory, exc)
                else:
                    logging.exception("[启动] 共享目录暂不可用，3秒后重试")
                time.sleep(3)
        global _ledger
        try:
            _ledger = BoardLedger(os.getcwd())
        except Exception:
            logging.exception("[台账] 初始化失败，请检查程序目录写权限及原有台账，保留设备数据")
            raise
        try:
            sync_non_board_files(directory, resPath)
            _run_monitor(check, monitor, directory, resPath, okPath, ngPath, buffer_src, buffer_dst, review_models)
        except Exception:
            logging.exception("[监控] 启动失败，请检查待回写记录和路径")
            raise
        finally:
            _ledger.close()
            _ledger = None


def _run_monitor(check, monitor, directory, resPath, okPath, ngPath, buffer_src, buffer_dst, review_models):
    pending_ok_files = {}
    ng_skip_until = {}
    reported_duplicates = set()
    candidates = deque()
    # 本地待回写批次独立于共享盘。重启时只补交未完成步骤。
    journal = 'ngbuffer_pending.json'
    pending = None
    last_access_error = None
    if os.path.exists(journal):
        with open(journal, encoding='utf-8') as f:
            pending = json.load(f)
        if pending['source'] != buffer_src or pending['target'] != buffer_dst:
            raise ValueError("待回写批次路径与当前配置不一致，请先恢复原路径完成回写")
        logging.warning("[NGBuffer] 恢复上次未完成的回写")
    immediate = True
    last_maintenance = time.monotonic()
    while check:
        try:
            if pending is not None:
                monitor.worker.set('NGBuffer回写')
                with board_context(stage='NGBuffer回写'):
                    try:
                        if not os.path.exists(journal):
                            _save_json_atomic(journal, pending)
                        delivered = _deliver_batch(buffer_src, buffer_dst, pending, journal)
                    except OSError as exc:
                        if _buffer_error(exc) != last_access_error:
                            last_access_error = _buffer_error(exc)
                            logging.warning("[NGBuffer] 回写访问失败，保留批次，1秒后重试 %s", last_access_error)
                        time.sleep(1)
                        continue
                    if not delivered:
                        logging.warning("[NGBuffer] 回写未完成，1秒后重试")
                        time.sleep(1)
                        continue
                if last_access_error is not None:
                    logger.info("[NGBuffer] 回写已恢复")
                    last_access_error = None
                pending = None
                immediate = True

            records = monitor.next_records(immediate)
            immediate = False
            monitor.worker.set('读取配置')
            config = read_threshold_from_config(directory=directory)
            _, _, lag, _, _, _ = config
            records = _pending_inspections(records, buffer_src, reported_duplicates)
            # 持续来板时每30秒最多穿插一块维护任务，之后重新读取队列。
            if not candidates and not monitor.candidates.empty():
                candidates.extend(monitor.candidates.get_nowait())
            if candidates and (not records or time.monotonic() - last_maintenance >= 30):
                candidate = candidates.popleft()
                last_maintenance = time.monotonic()
                if candidate[1] not in monitor.buffer_ts:
                    monitor.worker.set(f'{candidate[0]}搬运 {candidate[1]}')
                    _handle_candidate(candidate, directory, resPath, buffer_src, lag)
                    immediate = True
                    continue
            monitor.worker.set('分发任务')
            # ---------- NGBuffer 批量 ----------
            if records:
                completed = []
                try:
                    _process_records(records, completed, pending_ok_files, ng_skip_until,
                                     monitor, directory, resPath, okPath, ngPath, config, review_models)
                finally:
                    # 后一块板访问失败时仍提交之前已完成的板。
                    if completed:
                        pending = dict(source=buffer_src, target=buffer_dst,
                                       items=completed, delivered=False)
                        logger.debug("[NGBuffer回写] 准备提交 %d 条", len(completed))

            monitor.worker.set('空闲')
        except PermissionError as exc:
            _retry_warning("监控", exc.filename or directory, exc)
            time.sleep(3)
        except Exception:
            logging.exception("监控主循环出现异常")
            time.sleep(3)


def _cleanup_temp_insp_result(directory, image_dir, src_image_base):
    """单板搬运成功后清理对应的协同目录。"""
    temp_root = os.path.join(directory, 'TempInspResult')
    temp_dir = os.path.join(temp_root, os.path.relpath(image_dir, src_image_base))
    if os.path.exists(temp_dir):
        try:
            FS.rmtree(temp_dir, ignore_errors=True)
        except Exception as e:
            logging.warning(f"清理 TempInspResult 失败: {e}")


def _process_records(records, records_to_append, pending_ok_files, ng_skip_until,
                     monitor, directory, resPath, okPath, ngPath, config, review_models):
    okrange, collect, lag, debug, shopfloor_dir, max_ng_windows = config
    ok_records = [r for r in records if '@OK@' in r[1]]
    ng_records = [r for r in records if '@OK@' not in r[1]]
    now = time.time()
    for stamp, until in list(ng_skip_until.items()):
        if until <= now:
            del ng_skip_until[stamp]

    if ok_records:
        logger.debug(f"[OK批量] 本轮处理 {len(ok_records)} 条 @OK@ 记录")
        for rec in ok_records:
            timestamp = parse_ngbuffer_record(rec)

            monitor.worker.set(f'定位单板 {timestamp}')
            with board_context(timestamp or '-', stage='OK批量'):
                if not timestamp:
                    records_to_append.append((rec, True))
                    continue

                if _is_ok_board_handled(timestamp):
                    records_to_append.append((rec, True))
                    continue

                pending = pending_ok_files.setdefault(timestamp, {'retry_count': 0, 'last_attempt': 0})
                if pending['last_attempt'] and time.time() - pending['last_attempt'] < 30:
                    continue

                src_image_base = os.path.join(directory, 'Image')
                dst_image_base = os.path.join(resPath, 'Image')
                image_dir = find_timestamp_dir(src_image_base, timestamp)
                image_dir_in_dst = False
                if not image_dir:
                    image_dir = find_timestamp_dir(dst_image_base, timestamp)
                    if image_dir:
                        image_dir_in_dst = True

                if not image_dir:
                    pending['retry_count'] += 1
                    pending['last_attempt'] = time.time()
                    if pending['retry_count'] >= 5:
                        records_to_append.append((rec, True))
                        del pending_ok_files[timestamp]
                    continue

                if image_dir_in_dst:
                    records_to_append.append((rec, True))
                    del pending_ok_files[timestamp]
                    continue

                waited = 0
                while not any(f.startswith('Total result') for f in os.listdir(image_dir)) and waited < 2:
                    time.sleep(0.5)
                    waited += 0.5

                monitor.worker.set(f'单板稳定检测 {timestamp}')
                wait_io_for_path(image_dir, lag)
                monitor.worker.set(f'搬运单板 {timestamp}')
                _cleaned = sync_and_move_board_packages(image_dir, directory, resPath,
                                                        is_now_all_ok=False, delete_source=True)
                if not _cleaned:
                    logging.warning("[OK批量] 搬运未完成，保留记录 %s", timestamp)
                    pending['last_attempt'] = time.time()
                    continue
                _cleanup_temp_insp_result(directory, image_dir, src_image_base)
                sync_resultdata_for_board(timestamp, directory, resPath)

                records_to_append.append((rec, True))
                _mark_ok_board_handled(timestamp)

                del pending_ok_files[timestamp]

    if ng_records:
        now_ts_check = time.time()
        processable_ng = []
        pending_ng = []
        grouped = {}
        for rec in ng_records:
            grouped.setdefault(rec[1], []).append(rec)
        for duplicates in grouped.values():
            rec = duplicates[0]
            _ts = parse_ngbuffer_record(rec)
            if _ts and _ts in ng_skip_until and now_ts_check < ng_skip_until[_ts]:
                pending_ng.append(rec)
            else:
                processable_ng.append(rec)

        if pending_ng:
            logger.debug(f"[NG批量] {len(pending_ng)} 条处于冷却期，跳过不占名额")
        logger.debug(f"[NG批量] 可处理 {len(processable_ng)} 条（上限 {MAX_NG_PER_BATCH}）")

        to_process = processable_ng[:MAX_NG_PER_BATCH]

        for rec in to_process:
            timestamp = parse_ngbuffer_record(rec)

            monitor.worker.set(f'定位单板 {timestamp}')
            with board_context(timestamp or '-', stage='NG批量'):
                if not timestamp:
                    records_to_append.extend((item, False) for item in grouped[rec[1]])
                    continue

                image_dir = None
                image_dir_in_dst = False
                src_image_base = os.path.join(directory, 'Image')
                dst_image_base = os.path.join(resPath, 'Image')
                for _ in range(3):
                    image_dir = find_timestamp_dir(src_image_base, timestamp)
                    if not image_dir:
                        image_dir = find_timestamp_dir(dst_image_base, timestamp)
                        if image_dir:
                            image_dir_in_dst = True
                    if image_dir:
                        break
                    time.sleep(0.5)

                if not image_dir:
                    ng_skip_until[timestamp] = time.time() + 5
                    logging.warning(f"[NG批量] 找不到 Image 文件夹 [{timestamp}]，冷却5秒")
                    continue
                ng_skip_until.pop(timestamp, None)

                ng_xml_path = os.path.join(image_dir, 'Total result NG.xml')
                waited = 0
                while not os.path.isfile(ng_xml_path) and waited < 8:
                    time.sleep(0.5)
                    waited += 0.5
                if not os.path.isfile(ng_xml_path):
                    ng_skip_until[timestamp] = time.time() + 5
                    logging.warning(f"[NG批量] NG.xml 超时未生成，冷却5秒")
                    continue

                monitor.worker.set(f'单板稳定检测 {timestamp}')
                if not wait_io_for_path(image_dir, lag, require_stable=True):
                    ng_skip_until[timestamp] = time.time() + 5
                    continue

                # 取板和处理之间设备可能已更新队列。只在 NG 复判前复查，避免旧快照搬错板。
                try:
                    latest = _parse_buffer(_read_bytes(monitor.buffer_src))
                except (OSError, ValueError) as exc:
                    _retry_warning("NGBuffer复判前复查", monitor.buffer_src, exc)
                    break
                if not any(bp == rec[1] for _, bp in latest):
                    logger.debug("[NG批量] 队列已变化，跳过旧记录 %s", timestamp)
                    continue

                if debug == 1:
                    is_now_all_ok = False
                else:
                    try:
                        ng_window_count = _count_ng_windows(ng_xml_path)
                    except Exception:
                        ng_window_count = 0

                    if max_ng_windows > 0 and ng_window_count > max_ng_windows:
                        logging.warning(
                            f"[NG批量] 板件 {timestamp} NG窗口数 {ng_window_count} > 上限 {max_ng_windows}，跳过AI复判直接搬运")
                        is_now_all_ok = False
                    else:
                        try:
                            monitor.worker.set(f'AI复判 {timestamp}')
                            is_now_all_ok = process_single_xml(
                                ng_xml_path, image_dir, okrange, collect,
                                okPath, ngPath, shopfloor_dir, directory, resPath, review_models)
                        except Exception as e:
                            logging.error(f"[NG批量] 复判 {timestamp} 异常: {e}", exc_info=True)
                            is_now_all_ok = False

                monitor.worker.set(f'搬运单板 {timestamp}')
                if not image_dir_in_dst:
                    _cleaned = sync_and_move_board_packages(
                        image_dir, directory, resPath,
                        is_now_all_ok=is_now_all_ok, delete_source=True)
                    if not _cleaned:
                        logging.warning("[NG批量] 搬运未完成，保留记录 %s", timestamp)
                        ng_skip_until[timestamp] = time.time() + 5
                        continue
                    _cleanup_temp_insp_result(directory, image_dir, src_image_base)

                records_to_append.extend((item, is_now_all_ok) for item in grouped[rec[1]])

                _mark_ok_board_handled(timestamp)
