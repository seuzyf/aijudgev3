"""Only the latest preview is shared. Never block production on a viewer."""
import logging
import os
import threading
import time

WIDTH, HEIGHT = 960, 720
_channel = None
_READY = threading.Condition()
_pending = None
PREVIEW_PERIOD_MS = 120


class PreviewBuffer:
    def __init__(self, ctx):
        self.enabled = ctx.RawValue('b', True)
        self.submitted = ctx.RawValue('I', 0)
        self.pixels = ctx.RawArray('B', WIDTH * HEIGHT * 3)
        self.info = ctx.RawArray('I', 3)
        self.captured = ctx.RawValue('d', 0.)
        self.caption = ctx.RawArray('c', 256)
        self.guard = ctx.Lock()
        self.last_seen = 0

    def put(self, rgb, caption, captured):
        h, w = rgb.shape[:2]
        # 仅预览线程短暂等待界面取完上一帧，不占用生产线程。
        if not self.guard.acquire(timeout=0.1):
            logging.warning("[图片预览] 写入超时，跳过 %s", caption)
            return
        try:
            memoryview(self.pixels).cast('B')[:rgb.nbytes] = memoryview(rgb).cast('B')
            self.captured.value = captured
            self.caption.value = caption.encode('utf-8')[:255]
            self.info[1], self.info[2] = w, h
            self.info[0] += 1
        finally:
            self.guard.release()

    def take(self):
        if self.last_seen == self.info[0] or not self.guard.acquire(False):
            return None
        try:
            self.last_seen, w, h = self.info
            data = bytes(memoryview(self.pixels).cast('B')[:w*h*3])
            return data, w, h, self.caption.value.decode('utf-8', 'ignore'), self.captured.value
        finally:
            self.guard.release()


def connect(buffer):
    global _channel
    _channel = buffer
    threading.Thread(target=_render_latest, name='preview', daemon=True).start()


def publish(path, result, image=None):
    """交给预览线程后不再修改图像。仅保留一个待转换的引用，绝不排队阻塞复判。"""
    global _pending
    if _channel is None or (image is None and not _channel.enabled.value):
        return
    try:
        # 原文件可能在复判后立即移动，缺少解码帧时先保留压缩字节。
        captured = time.time()
        raw = None
        if image is None:
            with open(path, 'rb') as stream:
                raw = stream.read()
        with _READY:
            _pending = path, result, image, raw, captured
            _channel.submitted.value += 1
            _READY.notify()
    except Exception as exc:
        logging.warning('预览图片失败 %s %s', path, exc)


def _render_latest():
    global _pending
    while True:
        with _READY:
            _READY.wait_for(lambda: _pending is not None)
            # 隐藏时保留最新解码图，不缩放、不排队。恢复窗口无需等下一块板。
            while not _channel.enabled.value:
                _READY.wait(timeout=PREVIEW_PERIOD_MS / 1000)
            frame, _pending = _pending, None
        started = time.monotonic()
        try:
            _render(*frame)
        except Exception as exc:
            logging.warning('[图片预览] 转换失败 %s %s', frame[0], exc)
        finally:
            del frame
        remaining = PREVIEW_PERIOD_MS/1000 - (time.monotonic()-started)
        if remaining > 0:
            time.sleep(remaining)


def _render(path, result, image, raw, captured):
    import cv2
    import numpy as np
    if image is None:
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解码预览图")
    is_rgb = not isinstance(image, np.ndarray)
    frame = np.asarray(image)
    h, w = frame.shape[:2]
    scale = min(WIDTH / w, HEIGHT / h)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, int(w*scale)), max(1, int(h*scale))),
                           interpolation=cv2.INTER_AREA)
    if not is_rgb:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"预览图格式不支持 {frame.shape} {frame.dtype}")
    _channel.put(np.ascontiguousarray(frame), f'{result}   /   {os.path.basename(path)}', captured)
