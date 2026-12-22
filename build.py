"""Windows 目录式打包。所有输出都在 v3 下，现场资源只读。"""
import argparse
from datetime import date
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys

from utils import DEVICE_MODULE_MAP

ROOT = Path(__file__).resolve().parent
RULES = ("benchuangV2.xlsx", "benchuangV4.xlsx")
ICONS = ("img/icon.ico", "img/icon.png")
BASE = ("PyInstaller", "psutil", "PyQt5", "openpyxl", "yaml", "numpy", "cv2", "onnxruntime")
OPTIONAL = ("torch", "torchvision", "pandas", "PIL", "timm", "ultralytics",
            "pyautogui", "sklearn", "paddle", "paddleocr", "paddlex", "pypdfium2")


def model_files():
    # 沿用运行时规则，禁判行和未启用的 V4 模板行不要求提供模型。
    from benchuang_review import compile_rules, OBB_MODEL_NAME

    names = {OBB_MODEL_NAME}
    for filename in RULES:
        rules = compile_rules((ROOT / filename).read_bytes(), smt=filename == "benchuangV4.xlsx")
        names.update(model for _, _, _, model, _ in rules if model)
    return sorted(names)


def copy_training(output):
    for name in ("local_train.py", "workbench_classes.py", "requirements-training.txt",
                 "aoi_train_studio/core/__init__.py", "aoi_train_studio/core/cls_trainer.py",
                 "aoi_train_studio/core/obb_trainer.py"):
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)


def copy_resources(source, output, training=False):
    if training:
        copy_training(output)
    for name in RULES + ICONS:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for folder in ("model", "temp"):
        target = output / folder
        target.mkdir(exist_ok=True)
        if (source / folder).is_dir():
            shutil.copytree(source / folder, target, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".gitkeep"))
    click = source / "img/click.jpg"
    if click.is_file():
        shutil.copy2(click, output / "img/click.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, default=ROOT,
                        help="包含 model、temp、img/click.jpg 的旧版安装目录，默认使用 v3")
    parser.add_argument("--training", action="store_true", help="工程版，附带本机训练入口与脚本")
    args = parser.parse_args()
    source = args.resources.resolve()
    if not source.is_dir():
        parser.error(f"找不到资源目录 {source}")
    # 禁止从打包输出读取，避免 PyInstaller 清理同名目录时删除输入资源。
    if source == ROOT / "dist" or ROOT / "dist" in source.parents:
        parser.error("请将资源放到 v3 或其他安装目录，不能使用 v3/dist 中的文件")
    missing = [name for name in RULES + ICONS if not (ROOT / name).is_file()]
    if missing:
        parser.error("缺少打包文件 " + ", ".join(missing))
    missing = [name for name in BASE if find_spec(name) is None]
    if missing:
        parser.error("缺少依赖 " + ", ".join(missing) + "，请先安装 requirements.txt")
    optional = [name for name in OPTIONAL if find_spec(name) is None]
    models = [name for name in model_files() if not (source / "model" / name).is_file()]

    today = date.today()
    app = f"AOI智能复判系统V3.{today.month}.{today.day}"
    if args.training:
        app += "-工程版"
    cmd = [sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
           "--onedir", "--noconsole", "--name", app, "--icon", ICONS[0]]
    if not args.training:
        cmd.extend(["--exclude-module", "training_view"])
    for module in (*DEVICE_MODULE_MAP.values(), "openpyxl"):
        cmd.extend(["--hidden-import", module])
    # yw.pkl 还原 sklearn 对象时依赖动态导入。
    if "sklearn" not in optional:
        cmd.extend(["--hidden-import", "sklearn.neighbors"])
    for module in ("onnxruntime", "cv2", "ultralytics", "pypdfium2", "paddlex", "paddleocr"):
        if module not in optional:
            cmd.extend(["--collect-all", module])
    subprocess.run(cmd + ["main.py"], cwd=ROOT, check=True)
    output = ROOT / "dist" / app
    copy_resources(source, output, args.training)
    print(f"打包输出 {output}")
    if models:
        print("警告：缺少奔创模型，部署前请补入 model 目录：" + ", ".join(models))
    if optional:
        print("警告：缺少部分设备依赖，相关功能不可用：" + ", ".join(optional))
    if not (output / "img/click.jpg").is_file() or not any((output / "temp").iterdir()):
        print("提示：Saki 需要现场 img/click.jpg 和 temp 模板。")


if __name__ == "__main__":
    main()
