"""复判历史的后台查询和虚拟表格。"""
import logging
from PyQt5 import QtCore, QtGui, QtWidgets as W
from PyQt5.QtCore import Qt, QDate
from mainForm import CalendarField, DropDown, Metrics, STYLE, button, label, panel, draw_result, result_key
from history_stats import History, PAGE_SIZE, ZERO
from history_store import COLUMNS


class Result(QtCore.QObject):
    finished = QtCore.pyqtSignal(object, str)


class Load(QtCore.QRunnable):
    def __init__(self, history, filters, callback):
        super().__init__()
        self.history = history
        self.filters = filters
        self.signal = Result()
        self.signal.finished.connect(callback, Qt.QueuedConnection)

    def run(self):
        try:
            result = self.history.run(self.filters)
        except Exception as exc:
            self.signal.finished.emit(None, str(exc))
        else:
            self.signal.finished.emit(result, '')


class Records(QtCore.QAbstractTableModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []

    def rowCount(self, parent=QtCore.QModelIndex()):
        return len(self.rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return len(COLUMNS)

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole:
            return COLUMNS[section] if orientation == Qt.Horizontal else section + 1

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return
        value = self.rows[index.row()][index.column()]
        if role in (Qt.DisplayRole, Qt.ToolTipRole):
            return value
        if role == Qt.AccessibleTextRole and index.column() == 5:
            return value

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()


class ResultBadge(W.QStyledItemDelegate):
    def paint(self, painter, option, index):
        key = result_key(index.data() or '')
        if not key:  # 未判定、NONE 等原样显示，不标成 NG
            super().paint(painter, option, index)
            return
        opt = W.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ''
        style = opt.widget.style() if opt.widget else W.QApplication.style()
        style.drawControl(W.QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        painter.save()
        painter.setClipRect(option.rect)
        center = QtCore.QRectF(option.rect).center()
        draw_result(painter, QtCore.QRectF(center.x()-30, center.y()-12, 60, 24), key)
        painter.restore()


class DataQueryDialog(W.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('数据查询')
        self.setStyleSheet(STYLE)
        self.resize(1220, 740)
        self.history = History()
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        head = W.QHBoxLayout()
        head.addWidget(label('复判记录', 'title'))
        head.addWidget(label('  /   AI 过滤率    ', 'sub'))
        self.message = label('正在加载')
        head.addWidget(self.message, 1)
        self.task = label('')
        head.addWidget(self.task)
        layout.addLayout(head)
        self.metrics = Metrics(query=True)
        if hasattr(parent, 'actionMotion'):
            self.metrics.set_motion(parent.actionMotion.isChecked())
        layout.addLayout(self.metrics)
        box, filters = panel(True, pad=12)
        self.start_date_edit = CalendarField(calendarPopup=True)
        self.end_date_edit = CalendarField(calendarPopup=True)
        self.start_date_edit.setDate(QDate.currentDate().addDays(-7))
        self.end_date_edit.setDate(QDate.currentDate())
        for edit in (self.start_date_edit, self.end_date_edit):
            edit.setDisplayFormat('yyyy-MM-dd')
            edit.setMinimumWidth(144)
        self.filter_combo = DropDown()
        self.filter_combo.setMinimumWidth(110)
        self.filter_combo.addItems(['任务令', '单板条码', '缺陷类型', '程序名'])
        self.filter_input = W.QLineEdit()
        self.filter_input.setClearButtonEnabled(True)
        self.filter_input.setPlaceholderText('输入关键词，可留空')
        self.query_button = button('查询', 'primary')
        self.reset = button('全部记录')
        for item in (self.start_date_edit, label('至'), self.end_date_edit, self.filter_combo,
                     self.filter_input, self.query_button, self.reset):
            filters.addWidget(item, int(item is self.filter_input))
        self.query_button.clicked.connect(self.on_query)
        self.reset.clicked.connect(self.all_records)
        self.filter_input.returnPressed.connect(self.on_query)
        layout.addWidget(box)
        box, inner = panel(pad=8)
        self.table_widget = W.QTableView()
        self.model = Records(self.table_widget)
        self.table_widget.setModel(self.model)
        self.table_widget.setItemDelegateForColumn(5, ResultBadge(self.table_widget))
        self.table_widget.setAlternatingRowColors(True)
        self.table_widget.setShowGrid(False)
        self.table_widget.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table_widget.setWordWrap(False)
        self.table_widget.horizontalHeader().setMinimumSectionSize(70)
        self.table_widget.verticalHeader().setDefaultSectionSize(34)
        for i, width in enumerate([115, 146, 144, 134, 125, 70, 205, 167]):
            self.table_widget.setColumnWidth(i, width)
        self.table_widget.horizontalHeader().moveSection(7, 0)
        self.table_widget.horizontalHeader().setStretchLastSection(True)
        inner.addWidget(self.table_widget)
        layout.addWidget(box, 1)
        nav = W.QHBoxLayout()
        self.back = button('上一页', 'compact')
        self.next_page = button('下一页', 'compact')
        self.position = label('')
        nav.addWidget(label(f'每页 {PAGE_SIZE} 条    ·    统计包含全部匹配记录'))
        nav.addStretch()
        nav.addWidget(self.back)
        nav.addWidget(self.position)
        nav.addWidget(self.next_page)
        layout.addLayout(nav)
        self.back.clicked.connect(lambda: self._load(self.filters, self.page-1))
        self.next_page.clicked.connect(lambda: self._load(self.filters, self.page+1))
        self.all_records()

    def all_records(self):
        self.filter_input.clear()
        self._load(('', '', '', ''))

    def on_query(self):
        start = self.start_date_edit.date().toString('yyyy-MM-dd')
        end = self.end_date_edit.date().toString('yyyy-MM-dd')
        if start > end:
            self.message.setStyleSheet('color:#ad2536;')
            self.message.setText('开始日期不能晚于结束日期')
            return
        self._load((start, end, self.filter_combo.currentText(), self.filter_input.text().strip()))

    def _load(self, filters, page=0):
        if not self.query_button.isEnabled():
            return
        self.filters = filters
        self.page = page
        self.back.setEnabled(False)
        self.next_page.setEnabled(False)
        self.query_button.setEnabled(False)
        self.reset.setEnabled(False)
        self.message.setStyleSheet('')
        self.message.setText('正在查询…')
        self.scope = '筛选结果' if filters[0] else '全部历史'
        QtCore.QThreadPool.globalInstance().start(Load(self.history, (*filters, page), self._loaded))

    @QtCore.pyqtSlot(object, str)
    def _loaded(self, result, error):
        self.query_button.setEnabled(True)
        self.reset.setEnabled(True)
        rows, task, current, totals, count = result or ([], '', ZERO, ZERO, 0)
        pages = max(1, (count + PAGE_SIZE - 1) // PAGE_SIZE)
        self.page = min(self.page, pages - 1)
        self.back.setEnabled(self.page > 0)
        self.next_page.setEnabled(self.page < pages - 1)
        self.position.setText(f'{self.page+1} / {pages}')
        self.table_widget.scrollToTop()
        self.model.replace(rows)
        self.metrics.display(totals, current)
        self.task.setText('当前任务令  ' + (task or '未提供'))
        self.message.setText(f'{self.scope}   ·   {count:,} 条记录' if rows else '未找到匹配记录')
        if error:
            self.message.setStyleSheet('color:#ad2536;')
            self.message.setText('历史记录读取失败，请查看运行日志')
            logging.warning('历史记录查询失败 %s', error)
