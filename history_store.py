"""各机型共用的本地历史文件。模型进程只依赖标准库。"""
import csv
import io
import logging
logger = logging.getLogger("aoi." + __name__)
import os
from datetime import datetime
from pathlib import Path
import shutil
import tempfile

COLUMNS = ['任务令', '程序名', '单板条码', '图片名', '缺陷类型', '结果', '检测详情', '日期']
LEGACY = COLUMNS[:6] + ['日期']


def normalize_row(row):
    if len(row) == 7:
        return row[:6] + [''] + row[6:]
    if len(row) != 8:
        raise ValueError(f"历史记录列数异常（{len(row)} 列）")
    return row


def _migrate(path, pending):
    # 先校验再替换。原文件占用、读取失败、列不完整时都不能用空历史覆盖。
    before = path.stat()
    with tempfile.NamedTemporaryFile('w', encoding='utf-8-sig', newline='',
                                     dir=path.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        for encoding in ('utf-8-sig', 'gbk'):
            try:
                with path.open(encoding=encoding, newline='') as source, \
                        temp.open('w', encoding='utf-8-sig', newline='') as output:
                    writer = csv.writer(output)
                    writer.writerow(COLUMNS)
                    for row in csv.reader(source, strict=True):
                        if row and row != LEGACY and row != COLUMNS:
                            writer.writerow(normalize_row(row))
                    writer.writerow(pending)
                break
            except UnicodeDecodeError:
                if encoding == 'gbk':
                    raise
        backup = path.with_name(path.name + datetime.now().strftime('.%Y%m%d%H%M%S%f.bak'))
        shutil.copy2(path, backup)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError('迁移期间历史文件发生变化')
        os.replace(temp, path)
        logger.debug("历史记录已升级，原文件备份于 %s", backup)
    finally:
        temp.unlink(missing_ok=True)


def write_to_history(task_order, program_name, board_code, image_name, ngtype, result,
                     detection_info=None):
    path = Path('history.csv')
    row = [task_order, program_name, str(board_code), image_name, ngtype,
           result, detection_info or '', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
    try:
        try:
            with path.open('rb') as src:
                header = src.readline()
                if header:
                    src.seek(-1, os.SEEK_END)
                    terminated = src.read(1) in (b'\n', b'\r')
        except FileNotFoundError:
            header = b''
        if header:
            try:
                columns = next(csv.reader([header.decode('utf-8-sig')]))
            except UnicodeDecodeError:
                columns = next(csv.reader([header.decode('gbk')]))
                if columns in (LEGACY, COLUMNS):
                    return _migrate(path, row)
            if columns not in (LEGACY, COLUMNS):
                raise ValueError('无法识别 history.csv 表头，已保留原文件')
            if columns == LEGACY and detection_info is not None:
                return _migrate(path, row)
        else:
            columns = COLUMNS if detection_info is not None else LEGACY
        # 单次写入完整记录，已有文件不重复写 BOM。
        buf = io.StringIO(newline='')
        writer = csv.writer(buf)
        if not header:
            writer.writerow(columns)
        elif not terminated:
            buf.write('\r\n')
        writer.writerow(row if columns == COLUMNS else row[:6] + row[7:])
        with path.open('ab') as dest:
            dest.write(buf.getvalue().encode('utf-8' if header else 'utf-8-sig'))
    except (OSError, UnicodeError, csv.Error, ValueError):
        logging.exception("写入 history.csv 失败，保留已有历史记录")
