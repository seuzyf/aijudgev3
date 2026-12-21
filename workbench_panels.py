"""离线任务配置、对比与存储设置。"""

import json
import csv
from pathlib import Path
from PyQt5 import QtWidgets as W, QtGui as G
from mainForm import button, label, DropDown
from workbench_tasks import comparison_rows, curve
from sample_store import settings, atomic, SETTINGS


def combo(items):
    c = DropDown()
    c.addItems(items)
    return c


def action(row, text, slot, role="compact"):
    b = button(text, role)
    if role in ("start", "stop"):
        b.setIcon(G.QIcon())
        b.setMinimumWidth(95)
    b.setAutoDefault(False)
    b.clicked.connect(lambda: slot())
    row.addWidget(b)
    return b


class Options(W.QDialog):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(540)
        self.outer = W.QVBoxLayout(self)
        self.contents = W.QWidget()
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidget(self.contents)
        self.outer.addWidget(scroll)
        self.form = W.QFormLayout(self.contents)
        self.form.setSpacing(7)
        self.form.addRow(label(title, "title"))
        self.fields = {}
        self.browse = {}

    def field(self, key, title, value, lo=0, hi=1, files=None):
        if isinstance(value, list):
            obj = combo(value)
        elif isinstance(value, bool):
            obj = W.QCheckBox(title)
            obj.setChecked(value)
        elif isinstance(value, (float, int)):
            obj = W.QDoubleSpinBox() if isinstance(value, float) else W.QSpinBox()
            if isinstance(value, float):
                obj.setDecimals(4)
                obj.setSingleStep(0.01)
            obj.setRange(lo, hi)
            obj.setValue(value)
        else:
            obj = W.QLineEdit(str(value))
        if files:
            row = W.QHBoxLayout()
            row.addWidget(obj)

            def choose():
                path = (
                    W.QFileDialog.getExistingDirectory(self, title)
                    if files == "dir"
                    else W.QFileDialog.getOpenFileName(self, title, "", files)[0]
                )
                if path:
                    obj.setText(path)

            self.browse[key] = action(row, "浏览", choose)
            self.form.addRow(title, row)
        elif isinstance(value, bool):
            self.form.addRow(obj)
        else:
            self.form.addRow(title, obj)
        self.fields[key] = obj
        return obj

    def ask(self, text="确定"):
        row = W.QHBoxLayout()
        row.addStretch()
        action(row, "取消", self.reject)
        action(row, text, self.accept, "primary")
        self.outer.addLayout(row)
        self.resize(
            max(615, self.contents.sizeHint().width() + 64),
            min(
                self.contents.sizeHint().height() + 87,
                W.QApplication.primaryScreen().availableGeometry().height() - 65,
            ),
        )
        if not self.exec_():
            return

        def value(obj):
            if isinstance(obj, W.QComboBox):
                return obj.currentText()
            if isinstance(obj, W.QCheckBox):
                return obj.isChecked()
            if isinstance(obj, W.QLineEdit):
                return obj.text().strip()
            return obj.value()

        return {k: value(v) for k, v in self.fields.items()}


def job_options(parent, count, obb=False, workspace=None):
    workspace = workspace or ("OBB" if obb else "CLS")
    boxes = workspace == "OBB"
    d = Options(parent, f"{workspace}   /   {'自动预标注' if obb else '批量复测'}   ·   {count:,} 张")
    d.field("name", "任务名称", "OBB 预标注" if obb else workspace + " 复测")
    kinds = ["OBB"] if obb else ["OBB", "规则"] if boxes else ["CLS", "仅阈值", "规则"]
    mode = d.field("kind", "测试方式", kinds)
    d.field("path", "离线模型", "", files="模型 (*.onnx *.pt)" if boxes else "模型 (*.onnx)")
    if not obb:
        d.field("book", "指定规则表（可选）", "", files="Excel (*.xlsx)")
    if boxes:
        names = d.field("yaml", "类别表（可选）", "", files="YAML (*.yaml *.yml)")
        names.setPlaceholderText("默认读取模型元数据、同名 YAML 或旧版奔创映射")
        d.field("format", "OBB 输出", ["自动", "原始", "端到端"])
        d.field("confidence", "检测置信度", 0.5)
        d.field("iou", "旋转框 NMS IoU", 0.45)
        d.field("size", "动态输入边长", 1024, 32, 4096)
        d.field("target", "目标选择", ["中心优先", "最近", "最高分", "全部"])
        d.field("skip", "跳过已人工确认的框和背景", obb)
    else:
        d.field("threshold", "放行阈值", 0.8)
        d.field("original", "使用每条记录的原阈值（若有）", False)
    d.field("threads", "CPU 线程", 1, 1, 16)
    d.field("gpu", "使用 CUDA（需要 GPU 环境）", False)
    d.field("reuse", "复用同权重和同参数的预测", True)
    if boxes:
        d.form.addRow(label("仅加载可信来源的 PT 权重。"))
    if not obb:
        d.form.addRow(label(f"规则重放仅处理路由到 {workspace} 的窗口。"))

    def update():
        k = mode.currentText()
        for key in ("path", "book"):
            if key in d.fields:
                use = (k == "规则") if key == "book" else k in ("CLS", "OBB")
                d.fields[key].setEnabled(use)
                d.browse[key].setEnabled(use)
        if boxes:
            d.fields["confidence"].setEnabled(k == "OBB")
            d.fields["skip"].setEnabled(k == "OBB")
        else:
            d.fields["threshold"].setEnabled(k != "规则")
            d.fields["original"].setEnabled(k == "CLS")
        for key in ("threads", "gpu", "reuse"):
            d.fields[key].setEnabled(k != "仅阈值")

    mode.currentTextChanged.connect(update)
    update()
    opts = d.ask("加入任务")
    if opts:
        kind = opts["kind"]
        opts["workspace"] = workspace
        if kind in ("CLS", "OBB") and not Path(opts["path"]).is_file():
            raise ValueError("请选择有效模型")
        opts["original"] = kind == "CLS" and opts.get("original", False)
        opts["skip"] = kind == "OBB" and opts.get("skip", False)
        if kind in ("规则", "仅阈值"):
            opts["path"] = ""
        if kind != "规则":
            opts["book"] = ""
        return opts


def storage_options(parent):
    current = settings()
    d = Options(parent, "采集与存储")
    d.field("root", "本地库目录", current["root"], files="dir")
    d.field("free", "预留磁盘空间 (GiB)", current["free"], 1, 100000)
    d.field("limit", "原图上限 (GiB，0 不限)", current["limit"], 0, 100000)
    d.field("days", "归档提醒天数 (0 关闭)", current["days"], 0, 9999)
    d.field("unmatched", "另收集未匹配规则的器件（增加共享盘读取）", current["unmatched"])
    d.field("failed", "保留无有效推理分数的样本", current["failed"])
    d.form.addRow(label("切换目录不会搬迁旧库。请退出并重开工作台，旧归档独立保留。"))
    opts = d.ask("保存设置")
    if opts:
        if not opts["root"]:
            raise ValueError("请指定目录")
        path = Path(opts["root"]).resolve()
        if str(path).startswith(("\\\\", "//")):
            raise ValueError("SQLite 请使用本地磁盘")
        path.mkdir(parents=True, exist_ok=True)
        atomic(SETTINGS, json.dumps(opts, ensure_ascii=False).encode())
        W.QMessageBox.information(parent, "已保存", "生产端将在下一次采集时更新。切换库目录后需重开工作台。")


def job_mode(options):
    if options.get("workspace"):
        return options["workspace"]
    return {"OBB": "OBB", "规则": "mixed"}.get(options["kind"], "CLS")


def choose_jobs(db, mode=None):
    return [
        (i, f"#{i}  {name}  ·  {date} UTC")
        for i, name, date, options in db.execute("SELECT id,name,created,options FROM jobs ORDER BY id DESC")
        if not mode or job_mode(json.loads(options)) in (mode, "mixed")
    ]


def table(headers):
    t = W.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    t.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def append(t, values):
    r = t.rowCount()
    t.insertRow(r)
    for j, v in enumerate(values):
        t.setItem(r, j, W.QTableWidgetItem(str(v if v is not None else "—")))


class Compare(W.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.host = parent
        self.setWindowTitle("OBB 模型对比" if parent.obb else "CLS 模型对比与阈值分析")
        self.resize(1050, 700)
        layout = W.QVBoxLayout(self)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        jobs = choose_jobs(parent.db, parent.mode)
        self.old = combo(["生产记录"] + [n for i, n in jobs])
        self.new = combo([n for i, n in jobs])
        self.ids = [i for i, n in jobs]
        controls.addWidget(self.old, 1)
        controls.addWidget(label("对比"))
        controls.addWidget(self.new, 1)
        action(controls, "分析", self.load, "primary")
        self.stats = label("", "value")
        layout.addWidget(self.stats)
        tabs = W.QTabWidget()
        layout.addWidget(tabs)
        changes = W.QWidget()
        diff = W.QVBoxLayout(changes)
        row = W.QHBoxLayout()
        diff.addLayout(row)
        self.filter = combo(["全部差异", "新增放行", "新增拦截", "全部结果", "推理异常"])
        self.filter.currentIndexChanged.connect(self.display)
        row.addWidget(self.filter)
        action(row, "打开当前列表标注", self.edit)
        action(row, "导出 CSV", self.export)
        self.t = table(
            ["样本", "人工", "记录", "料号", "位号", "报错", "旧判", "新判", "分数", "耗时 ms", "详情"]
        )
        self.t.horizontalHeader().setDefaultSectionSize(78)
        self.t.cellDoubleClicked.connect(
            lambda i, j: self.host.editor([int(self.t.item(i, 0).text())], self.job)
        )
        diff.addWidget(self.t)
        self.count = label("")
        diff.addWidget(self.count)
        tabs.addTab(changes, "逐条结果")
        page = W.QWidget()
        analysis = W.QVBoxLayout(page)
        self.notes = label("")
        analysis.addWidget(self.notes)
        self.thresholds = table(["阈值", "放行数", "漏放", "误拦", "真 OK", "真 NG"])
        analysis.addWidget(self.thresholds)
        if not parent.obb:
            tabs.addTab(page, "阈值扫描")
        self.load()

    def load(self):
        old = ([0] + self.ids)[self.old.currentIndex()]
        self.job = self.ids[self.new.currentIndex()]
        self.rows = list(comparison_rows(self.host.db, old, self.job, self.host.scope, self.host.obb))
        up = sum(r["previous"] == "NG" and r["result"] == "OK" for r in self.rows)
        down = sum(r["previous"] == "OK" and r["result"] == "NG" for r in self.rows)
        pos = sum(r["result"] == "OK" for r in self.rows)
        binary = sum(r["result"] in ("OK", "NG") for r in self.rows)
        ms = sum(r["elapsed"] for r in self.rows) / max(len(self.rows), 1)
        self.stats.setText(
            f"对齐记录 {len(self.rows):,}    新增放行 {up}    新增拦截 {down}    新放行率 {pos/max(1,binary):.2%}    每条 {ms:.1f} ms（含缓存）"
        )
        if not binary:
            self.stats.setText(
                f"对齐记录 {len(self.rows):,}    无可统计的 OK/NG 判定    每条 {ms:.1f} ms（含缓存）"
            )
        self.display()
        if self.host.obb:
            return
        self.thresholds.setRowCount(0)
        best = None
        for t, passed, missed, blocked, ok, ng in curve(self.rows):
            append(self.thresholds, [f"{t:.2f}", passed, missed, blocked, ok, ng])
            if best is None and ok and ng and missed == 0:
                best = t
        note = (
            f"本批零漏放的最低扫描阈值 {best:.2f}" if best is not None else "缺少两类真值或无法实现本批零漏放"
        )
        if not (ok or ng):
            note = "暂无可用真值"
        self.notes.setText(f"{note}。按人工确认的二分类记录统计，同图多窗口计多次，仅供参考。")

    def display(self):
        self.t.setRowCount(0)
        mode = self.filter.currentIndex()
        self.visible = [
            r
            for r in self.rows
            if (
                r["previous"] != r["result"],
                r["previous"] == "NG" and r["result"] == "OK",
                r["previous"] == "OK" and r["result"] == "NG",
                True,
                r["result"] == "异常",
            )[mode]
        ]
        for r in self.visible[:500]:
            vals = list(r)
            vals[-2] = round(vals[-2], 2)
            vals[-1] = json.loads(vals[-1]).get("error", vals[-1])[:240]
            append(self.t, vals)
        self.count.setText(
            f"共 {len(self.visible):,} 条，表格展示前 500 条。双击单图，导出和标注覆盖当前列表。"
        )

    def edit(self):
        if self.visible:
            self.host.editor(list(dict.fromkeys(r["sample"] for r in self.visible)), self.job)

    def export(self):
        path = W.QFileDialog.getSaveFileName(self, "导出差异", "comparison.csv", "CSV (*.csv)")[0]
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow([self.t.horizontalHeaderItem(i).text() for i in range(self.t.columnCount())])
                for r in self.visible:
                    writer.writerow(
                        [
                            "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                            for v in r
                        ]
                    )
        except OSError as e:
            W.QMessageBox.warning(self, "导出失败", str(e))
