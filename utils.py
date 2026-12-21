import importlib
import logging
from pathlib import Path

DEVICE_MODULE_MAP = {
    "神州": "shenzhou",
    "神州SMT": "shenzhouSMT",
    "奔创SMT": "benchuangSMT",
    "奔创SMTv2": "benchuangv2",
    "奔创": "benchuang",
    "Saki": "saki",
    "KY": "ky",
    "智能电动异物检测": "yw"
}

def get_device_module(device_name):
    """
    根据设备名称返回对应的模块。
    :param device_name: 设备名，例如 "神州", "奔创", "Saki", "ky"
    :return: 导入的模块对象
    """
    module_name = DEVICE_MODULE_MAP.get(device_name)
    if not module_name:
        raise ImportError(f"不支持的设备类型: {device_name}")

    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(f"无法导入模块 {module_name}: {e}")


def read_config_text(path):
    raw = Path(path).read_bytes()
    try:
        return raw.decode('utf-8-sig'), 'utf-8-sig' if raw.startswith(b'\xef\xbb\xbf') else 'utf-8'
    except UnicodeDecodeError:
        return raw.decode('gbk'), 'gbk'


def read_device_settings(config_path, default_ok, with_lag=False):
    """旧设备与主程序共用配置编码。按各机型的原默认值补齐缺项。"""
    defaults = {'okRange': default_ok, 'collect': 0}
    if with_lag:
        defaults['lag'] = 1.0
    path = Path(config_path)
    try:
        text, encoding = read_config_text(path) if path.exists() else ('', 'gbk')
        values = {}
        for line in text.splitlines():
            key, sep, value = line.partition('=')
            key = key.strip()
            if sep and key in defaults:
                values[key] = type(defaults[key])(value.strip())
        missing = [key for key in defaults if key not in values]
        if missing:
            with path.open('a', encoding=encoding) as output:
                if text and not text.endswith(('\r', '\n')):
                    output.write('\n')
                for key in missing:
                    output.write(f'{key}={defaults[key]}\n')
        return tuple(values.get(k, v) for k, v in defaults.items())
    except (OSError, ValueError) as exc:
        logging.error('配置读取失败，使用设备默认值 %s', exc)
        return tuple(defaults.values())
