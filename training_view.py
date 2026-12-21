"""工作台本机训练。训练环境与复判进程隔离，输出只写候选目录。"""
import codecs
import json
from pathlib import Path
import re
import sys
import tempfile

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from mainForm import label
from workbench_panels import Options, action

APP = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent


class TrainingDialog(Options):
    def __init__(self, parent, mode, data=""):
        super().__init__(parent, f"{mode}   /   本机模型训练")
        self.mode = mode
        cls = mode == "CLS"
        self.setWindowFlags(self.windowFlags() | C.Qt.WindowMaximizeButtonHint)
        self.resize(800, min(770, W.QApplication.primaryScreen().availableGeometry().height()-55))
        self.contents.setStyleSheet("""
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {padding:4px 8px;min-height:20px;}
        """)
        self.prefs = C.QSettings("AOI", "V3LocalTrain")
        self.out = None
        self.running = False
        method = ["从零训练", "原模型增训"]
        if not cls:
            method.append("基础权重迁移")
        self.method = self.field("method", "训练方式", method)
        self.help = label("")
        self.help.setWordWrap(True)
        self.help.setStyleSheet("background:#eaf2ff;color:#194a80;padding:9px;border-radius:6px")
        self.form.addRow(self.help)
        path = self.field("data", "训练数据集", data, files="dir")
        path.setPlaceholderText("导出的 CLS 根目录，包含 train 和 val" if cls else "导出的 YOLO 根目录，包含 data.yaml")
        self.weight = self.field("weight", "训练权重", "", files="CLS (*.pth)" if cls else "OBB (*.pt)")
        self.weight.setPlaceholderText("仅使用可信的原始训练权重")
        self.field("folder", "输出位置", self.prefs.value("folder", str(APP / "training_runs")), files="dir")
        default = APP / "training_env" / "Scripts" / "python.exe"
        python = str(default if getattr(sys, "frozen", False) or default.exists() else sys.executable)
        self.field("python", "训练环境 Python", self.prefs.value("python", python), files="Python (*)")
        self.field("device", "计算设备", ["cpu", "cuda:0"])
        self.field("epochs", "训练轮数", 20, 1, 5000)
        self.field("batch", "批次大小", 8, 1, 1024)
        self.lr = self.field("lr", "初始学习率", .00015 if cls else .01, .0000001, 1.)
        self.lr.setDecimals(7)
        self.lr.setRange(.0000001, 1.)
        self.lr.setSingleStep(.00001 if cls else .001)
        if not cls:
            self.field("size", "图像边长", 1024, 64, 4096).setSingleStep(32)
        self.method.currentIndexChanged.connect(self.update_method)
        self.update_method()
        self.state = label("请先导出已确认的标注。训练结果不会覆盖生产模型。", "section")
        self.state.setWordWrap(True)
        self.outer.addWidget(self.state)
        self.bar = W.QProgressBar()
        self.outer.addWidget(self.bar)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setMaximumHeight(124)
        self.log.setStyleSheet("background:#10253c;color:#dfedff;padding:6px;border-radius:6px")
        self.outer.addWidget(self.log)
        row = W.QHBoxLayout()
        self.outer.addLayout(row)
        self.open_dir = action(row, "打开输出目录", self.open_output)
        row.addStretch()
        self.stop_btn = action(row, "停止训练", self.cancel, "stop")
        self.stop_btn.setEnabled(False)
        self.start_btn = action(row, "开始训练", self.start, "primary")
        self.proc = C.QProcess(self)
        self.proc.setProcessChannelMode(C.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read)
        self.proc.finished.connect(self.finish)
        self.proc.errorOccurred.connect(self.error)

    def update_method(self):
        idx = self.method.currentIndex()
        cls = self.mode == "CLS"
        self.lr.setValue((.00003 if idx else .00015) if cls else (.001 if idx == 1 else .01))
        self.weight.setEnabled(idx != 0)
        self.browse["weight"].setEnabled(idx != 0)
        note = ["随机初始化 " + ("ViT Tiny 224" if cls else "YOLO11n-OBB") + "，需完整数据集，少量错例不适合从零训练。",
                "请从训练电脑复制 " + ("含完整分类头的 ViT Tiny .pth。" if cls else "类别编号完全一致的 best.pt。"),
                "选择基础 OBB .pt，允许按数据集重建类别头。"][idx]
        self.help.setText(note + "  现场 ONNX 仅用于推理与复测。")

    def open_output(self):
        folder = self.out or Path(self.fields["folder"].text())
        if not folder.is_dir() or not G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(folder))):
            self.state.setText("输出目录尚未创建或无法打开")

    def start(self):
        if self.running:
            return
        try:
            f = self.fields
            exe = Path(f["python"].text().strip()).absolute()
            if not exe.is_file() or exe == Path(sys.executable) and getattr(sys, "frozen", False):
                raise ValueError("请选择安装了 requirements-training.txt 的 Python 训练环境")
            root = Path(f["data"].text().strip()).resolve()
            if not f["data"].text().strip() or not all((root / k).is_dir() for k in ("train", "val")):
                raise ValueError("请选择导出数据集的根目录，需要 train 和 val 两组")
            if self.mode == "OBB" and not (root / "data.yaml").is_file():
                raise ValueError("请使用工作台 YOLO 格式导出")
            size = f["size"].value() if "size" in f else 224
            if size % 32:
                raise ValueError("图像边长必须为 32 的倍数")
            weight = ""
            if self.method.currentIndex():
                p = Path(self.weight.text().strip()).resolve()
                suffix = ".pth" if self.mode == "CLS" else ".pt"
                if not p.is_file() or p.suffix.lower() != suffix:
                    raise ValueError(f"请选择可信的 {suffix} 文件，ONNX 无法直接增训")
                weight = str(p)
            folder = Path(f["folder"].text().strip()).resolve()
            if not f["folder"].text().strip() or root == folder or root in folder.parents:
                raise ValueError("输出位置应在数据集目录之外")
            script = APP / "local_train.py"
            if not script.is_file():
                raise ValueError("缺少本机训练模块 local_train.py")
            folder.mkdir(parents=True, exist_ok=True)
            self.out = Path(tempfile.mkdtemp(prefix=self.mode+"_", dir=str(folder)))
            cfg = dict(kind=self.mode, data=str(root), weight=weight, finetune=self.method.currentIndex()==1,
                       device=f["device"].currentText(), epochs=f["epochs"].value(),
                       lr=self.lr.value(), batch=f["batch"].value(), size=size)
            config = self.out / "config.json"
            config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8")
            self.prefs.setValue("python", str(exe))
            self.prefs.setValue("folder", str(folder))
        except (ValueError, OSError) as exc:
            self.state.setText(str(exc))
            return
        self.decoder = codecs.getincrementaldecoder("utf8")("replace")
        self.pending = ""
        self.cancelled = False
        self.running = True
        self.contents.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.bar.setRange(0, cfg["epochs"])
        self.bar.setValue(0)
        self.log.setPlainText(str(self.out))
        self.bar.setFormat("%v / %m 轮  ·  %p%")
        self.state.setText("正在加载训练环境并检查数据…")
        env = C.QProcessEnvironment.systemEnvironment()
        for key in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
            env.remove(key)
        env.insert("PYTHONUTF8", "1")
        if env.contains("LD_LIBRARY_PATH_ORIG"):
            env.insert("LD_LIBRARY_PATH", env.value("LD_LIBRARY_PATH_ORIG"))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(self.out))
        self.proc.start(str(exe), ["-u", str(script), str(config)])

    def read(self, final=False):
        raw = bytes(self.proc.readAllStandardOutput())
        if raw:
            try:
                with (self.out / "train.log").open("ab") as log:
                    log.write(raw)
            except OSError as exc:
                self.log.appendPlainText(str(exc))
        lines = (self.pending + self.decoder.decode(raw, final) + ("\n" if final else "")).replace("\r","\n").split("\n")
        self.pending = lines.pop()
        for line in lines:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
            if line.startswith("@epoch "):
                _, epoch, detail = line.split(" ", 2)
                self.bar.setValue(int(epoch))
                self.state.setText(f"第 {epoch} / {self.bar.maximum()} 轮   {detail}")
            if line:
                self.log.appendPlainText(line)

    def error(self, code):
        if code == C.QProcess.FailedToStart:
            self.log.appendPlainText(self.proc.errorString())
            self.finish(-1)

    def finish(self, code, status=C.QProcess.NormalExit):
        self.read(True)
        self.running = False
        self.contents.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        ok = code == 0 and status == C.QProcess.NormalExit
        self.state.setText("已停止，未完成的产物请勿使用" if self.cancelled else
                           "训练完成，请用候选模型批量复测" if ok else "训练失败，请检查日志及训练环境")

    def cancel(self):
        if self.running and W.QMessageBox.question(self, "停止训练", "立即停止本次训练？当前轮次可能未保存。") == W.QMessageBox.Yes:
            if self.running:
                self.cancelled = True
                self.proc.kill()

    def reject(self):
        if self.running:
            self.hide()
        else:
            super().reject()
