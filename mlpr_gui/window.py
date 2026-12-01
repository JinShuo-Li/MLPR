"""Desktop application for MLPR."""

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QPushButton, QSizeGrip, QSizePolicy, QSplitter, QStackedWidget,
                               QVBoxLayout, QWidget)

from .backend import EngineClient, configure_workspace, read_image
from .config import Config
from .preview import ImagePreview, image_pixmap
from .scan_head import ScanHead
from .style import STYLE, glyph, icon


ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
PLATE_COLORS = {'blue': '蓝色', 'green': '绿色', 'yellow': '黄色', 'white': '白色', 'black': '黑色'}
APP_ICON = Path(__file__).with_name('assets') / 'mlpr.ico'


def label(text, name=''):
    widget = QLabel(text)
    widget.setObjectName(name)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def button(text, name='', glyph_name=None, glyph_color='#a0c7d2'):
    widget = QPushButton(text)
    widget.setObjectName(name)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if glyph_name:
        widget.setIcon(icon(glyph_name, glyph_color))
        widget.setIconSize(QSize(18, 18))
    return widget


def segments(entries):
    frame = QFrame(objectName='segments')
    row = QHBoxLayout(frame)
    row.setContentsMargins(2, 2, 2, 2)
    row.setSpacing(2)
    group = QButtonGroup(frame)
    controls = []
    for index, text in enumerate(entries):
        control = button(text, 'segment')
        control.setCheckable(True)
        control.setMinimumHeight(27)
        group.addButton(control, index)
        row.addWidget(control)
        controls.append(control)
    controls[0].setChecked(True)
    return frame, group, controls


def placeholder(symbol, title, description):
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(8)
    symbol_view = QLabel(alignment=ALIGN_CENTER)
    symbol_view.setPixmap(glyph(symbol, '#527d90', size=48))
    heading = label(title, 'emptyTitle')
    heading.setAlignment(ALIGN_CENTER)
    detail = label(description, 'emptyCopy')
    detail.setAlignment(ALIGN_CENTER)
    detail.setWordWrap(True)
    layout.addStretch()
    layout.addWidget(symbol_view)
    layout.addSpacing(4)
    layout.addWidget(heading)
    layout.addWidget(detail)
    layout.addStretch()
    return widget, heading, detail


class DropStack(QStackedWidget):
    files_dropped = Signal(object)

    def __init__(self):
        super().__init__(objectName='canvas')
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            self.files_dropped.emit(event.mimeData().urls())
            event.acceptProposedAction()


class WindowToolbar(QWidget):
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.window().windowHandle().startSystemMove():
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().toggle_maximized()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)


class StatusIcon(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(19, 19)
        self.tone = 'normal'
        self.phase = 0
        self.timer = QTimer(self, interval=80)
        self.timer.timeout.connect(self.advance)

    def set_tone(self, tone):
        if tone != self.tone:
            self.tone = tone
            if tone == 'busy':
                self.phase = 0
                self.timer.start()
            else:
                self.timer.stop()
        self.update()

    def advance(self):
        self.phase = (self.phase + 1) % 7
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.tone == 'busy':
            painter.drawPixmap(1, 1, glyph('results', '#5e9fb1', size=17))
            painter.setPen(QColor('#a0f8ff'))
            painter.drawLine(5, 6 + self.phase, 13, 6 + self.phase)
        else:
            color = {'normal': '#6f879a', 'success': '#80dcad', 'warning': '#ffbd75'}[self.tone]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(6, 6, 7, 7)


class Worker(QObject):
    prepared = Signal(object, str, str, str)
    preparation_stage = Signal(str)
    stage = Signal(int, str)
    completed = Signal(int, object)
    failed = Signal(int, str, str)

    def __init__(self, engine):
        super().__init__()
        self.engine = engine

    @Slot(str)
    def prepare(self, preference):
        gpu = None
        device = 'cpu'
        note = ''
        try:
            gpu = self.engine.probe()
            if gpu and preference != 'cpu':
                device = 'cuda'
            elif preference == 'cuda':
                note = 'CUDA 不可用，当前使用 CPU。'
            try:
                self.engine.prepare(device, self.preparation_stage.emit)
            except (RuntimeError, MemoryError):
                if preference != 'auto' or device != 'cuda':
                    raise
                logging.exception('Automatic CUDA preparation failed; using CPU')
                device = 'cpu'
                note = 'CUDA 初始化失败，当前使用 CPU。'
                self.engine.prepare(device, self.preparation_stage.emit)
            self.prepared.emit(gpu, device, note, '')
        except Exception as exc:
            logging.exception('Inference preparation failed')
            self.prepared.emit(gpu, device, note, str(exc) or type(exc).__name__)

    @Slot(int, object, str)
    def recognize(self, token, source, device):
        try:
            result = self.engine.recognize(source, device, lambda value: self.stage.emit(token, value))
            self.completed.emit(token, result)
        except Exception as exc:
            logging.exception('MLPR inference failed on %s', device)
            if isinstance(exc, FileNotFoundError):
                title = '模型或推理配置文件缺失。'
            elif isinstance(exc, (ValueError, MemoryError)):
                title = str(exc)
            else:
                title = '推理失败，可重试或在设置中切换设备。'
            self.failed.emit(token, title, str(exc))

    @Slot()
    def shutdown(self):
        self.engine.close()


class MainWindow(QMainWindow):
    request_preparation = Signal(str)
    request_recognition = Signal(int, object, str)

    def __init__(self, engine=None, *, config=None):
        super().__init__()
        self.config = config or (engine.config if engine is not None else Config())
        self.setWindowTitle('MLPR')
        self.setWindowIcon(QIcon(str(APP_ICON)))
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.resize(1240, 790)
        self.setMinimumSize(880, 600)
        self.source = None
        self.result = None
        self.device = 'cpu'
        self.gpu_name = None
        self.is_ready = False
        self.probing = True
        self.preparation_requested = False
        self.pending_recognition = False
        self.closing = False
        self.generation = 0
        self.active_job = None
        self.last_directory = Path.home()
        self._build_ui()
        self._refresh_controls()
        self._set_status('正在检查推理环境…', 'busy')

        self.thread = QThread(self)
        self.worker = Worker(engine if engine is not None else EngineClient(config=self.config))
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self._prepare_selected)
        self.thread.finished.connect(self.worker.shutdown)
        self.thread.finished.connect(self.worker.deleteLater)
        self.request_preparation.connect(self.worker.prepare)
        self.request_recognition.connect(self.worker.recognize)
        self.worker.prepared.connect(self._device_prepared)
        self.worker.preparation_stage.connect(self._preparation_stage)
        self.worker.stage.connect(self._job_stage)
        self.worker.completed.connect(self._job_completed)
        self.worker.failed.connect(self._job_failed)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.preparation_requested:
            self.preparation_requested = True
            QTimer.singleShot(0, self.thread.start)

    @Slot()
    def _prepare_selected(self):
        self.probing = True
        self._refresh_controls()
        self._idle_status()
        self.request_preparation.emit(self.config.device)

    def _build_ui(self):
        root = QWidget(objectName='workspace')
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 10, 24, 0)
        layout.setSpacing(0)
        layout.addWidget(self._toolbar())
        layout.addSpacing(11)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(12)
        splitter.addWidget(self._preview_panel())
        splitter.addWidget(self._results_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([810, 370])
        layout.addWidget(splitter, 1)
        layout.addSpacing(9)
        line = QFrame(objectName='statusRule')
        line.setFixedHeight(1)
        layout.addWidget(line)
        layout.addWidget(self._status_bar())

        QShortcut(QKeySequence.StandardKey.Open, self, activated=self._open_dialog)
        QShortcut(QKeySequence('Ctrl+Return'), self, activated=self._start_recognition)
        QShortcut(QKeySequence('Ctrl+L'), self, activated=self._clear)

    def _toolbar(self):
        widget = WindowToolbar()
        row = QHBoxLayout(widget)
        self.toolbar_layout = row
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.open_button = button('导入图片', glyph_name='open')
        self.open_button.setToolTip('导入图片   Ctrl+O')
        self.start_button = button('开始识别', 'primary', 'run', '#173942')
        self.start_button.setMinimumWidth(113)
        self.start_button.setToolTip('开始识别   Ctrl+Enter')
        self.clear_button = button('清空', 'clearButton', 'clear')
        self.clear_button.setToolTip('清空   Ctrl+L')
        self.clear_button.setAccessibleName('清空')
        self.save_button = button('保存检测图', 'clearButton', 'save')
        self.save_button.setToolTip('保存检测图')
        self.save_button.setAccessibleName('保存检测图')
        self.open_button.clicked.connect(self._open_dialog)
        self.start_button.clicked.connect(self._start_recognition)
        self.clear_button.clicked.connect(self._clear)
        self.save_button.clicked.connect(self._save_detection)
        for control in (self.open_button, self.start_button, self.clear_button, self.save_button):
            control.setMinimumHeight(36)
            row.addWidget(control)
        row.addStretch()
        views, self.views, (self.original_button, self.detection_button) = segments(('原图', '检测图'))
        self.views.idClicked.connect(self._show_view)
        row.addWidget(views)

        self.zoom_out = button('−', 'zoom')
        self.zoom_out.setToolTip('缩小')
        self.zoom_in = button('+', 'zoom')
        self.zoom_in.setToolTip('放大')
        self.zoom_fit = button('适合窗口', 'zoom')
        self.zoom_text = label('—', 'zoomText')
        self.zoom_text.setFixedWidth(49)
        self.zoom_text.setAlignment(ALIGN_CENTER)
        self.zoom_out.clicked.connect(lambda: self.preview.zoom_by(1 / 1.25))
        self.zoom_in.clicked.connect(lambda: self.preview.zoom_by(1.25))
        self.zoom_fit.clicked.connect(lambda: self.preview.fit_image())
        for control in (self.zoom_out, self.zoom_text, self.zoom_in, self.zoom_fit):
            row.addWidget(control)

        self.settings_button = button('设置', 'zoom', 'settings')
        self.settings_button.setFixedHeight(33)
        menu = QMenu(self.settings_button)
        self.device_group = QActionGroup(menu)
        self.auto_action = menu.addAction('Auto')
        self.cpu_action = menu.addAction('CPU')
        self.cuda_action = menu.addAction('CUDA')
        self.device_actions = dict(auto=self.auto_action, cpu=self.cpu_action, cuda=self.cuda_action)
        for name, action in self.device_actions.items():
            action.setCheckable(True)
            action.setData(name)
            self.device_group.addAction(action)
        self.device_actions[self.config.device].setChecked(True)
        self.device_group.triggered.connect(self._device_selected)
        self.settings_button.setMenu(menu)
        row.addWidget(self.settings_button)
        row.addSpacing(8)

        for name, symbol, callback in (('最小化', 'minimize', self.showMinimized),
                                       ('最大化', 'maximize', self.toggle_maximized),
                                       ('关闭窗口', 'close', self.close)):
            control = button('', 'zoom', symbol)
            control.setFixedSize(30, 34)
            control.setIconSize(QSize(15, 15))
            control.setAccessibleName(name)
            control.setToolTip(name)
            control.clicked.connect(callback)
            row.addWidget(control)
            if symbol == 'maximize':
                self.maximize_button = control
        return widget

    def toggle_maximized(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, 'maximize_button'):
            name, symbol = ('还原窗口', 'restore') if self.isMaximized() else ('最大化', 'maximize')
            self.maximize_button.setIcon(icon(symbol, '#a0c7d2'))
            self.maximize_button.setAccessibleName(name)
            self.maximize_button.setToolTip(name)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'save_button'):
            compact = event.size().width() < 960
            self.toolbar_layout.setSpacing(3 if compact else 8)
            self.clear_button.setText('' if compact else '清空')
            self.save_button.setText('' if compact else '保存检测图')

    def _panel(self, title):
        panel = QFrame(objectName='panel')
        layout = QVBoxLayout(panel)
        layout.setSpacing(0)
        layout.setContentsMargins(1, 1, 1, 1)
        header = QWidget(objectName='panelHeader')
        header.setFixedHeight(47)
        row = QHBoxLayout(header)
        row.setContentsMargins(13, 0, 10, 0)
        row.addWidget(label(title, 'sectionTitle'))
        row.addStretch()
        layout.addWidget(header)
        return panel, layout, row

    def _preview_panel(self):
        panel = QFrame(objectName='panel')
        panel.setMinimumWidth(460)
        layout = QVBoxLayout(panel)
        layout.setSpacing(0)
        layout.setContentsMargins(1, 1, 1, 1)
        self.scan_head = ScanHead()
        rail = QHBoxLayout(self.scan_head)
        rail.setContentsMargins(13, 0, 13, 0)
        rail.addWidget(label('图像预览', 'sectionTitle'))
        rail.addStretch()
        layout.addWidget(self.scan_head)

        self.canvas = DropStack()
        self.preview = ImagePreview()
        self.preview.scan_pose_changed.connect(self.scan_head.set_pose)
        self.preview.zoom_changed.connect(lambda value: self.zoom_text.setText(f'{value:.0%}'))
        empty, _, _ = placeholder('image', '拖入图片', '也可通过「导入图片」选择文件\nJPG · PNG · BMP · WebP · TIFF')
        self.canvas.addWidget(empty)
        self.canvas.addWidget(self.preview)
        self.canvas.files_dropped.connect(self._accept_drop)
        self.preview.files_dropped.connect(self._accept_drop)
        self.preview.plate_clicked.connect(self._pick_plate)
        layout.addWidget(self.canvas, 1)

        tools = QWidget(objectName='previewTools')
        tools.setFixedHeight(37)
        tools_row = QHBoxLayout(tools)
        tools_row.setContentsMargins(12, 1, 8, 1)
        tools_row.setSpacing(4)
        self.filename = label('尚未导入图片', 'fileInfo')
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.filename.setMinimumWidth(64)
        tools_row.addWidget(self.filename, 1)
        layout.addWidget(tools)
        return panel

    def _results_panel(self):
        panel, layout, header = self._panel('识别结果')
        panel.setMinimumWidth(300)
        self.count = label('0 块', 'sectionCount')
        header.addWidget(self.count)
        self.result_stack = QStackedWidget(objectName='resultBody')
        empty, self.result_heading, self.result_detail = placeholder('results', '等待识别', '识别后将在此处显示车牌。')
        self.plate_list = QListWidget()
        self.plate_list.setAccessibleName('识别出的车牌')
        self.plate_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.plate_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.plate_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.plate_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.plate_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.plate_list.currentRowChanged.connect(self._result_selected)
        self.result_stack.addWidget(empty)
        self.result_stack.addWidget(self.plate_list)
        layout.addWidget(self.result_stack, 1)
        return panel

    def _status_bar(self):
        bar = QWidget()
        bar.setFixedHeight(34)
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 1, 0)
        row.setSpacing(7)
        self.status_icon = StatusIcon()
        self.status_text = label('', 'statusText')
        self.status_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.status_icon)
        row.addWidget(self.status_text, 1)
        row.addWidget(QSizeGrip(bar), 0, Qt.AlignmentFlag.AlignBottom)
        return bar

    @Slot(str)
    def _preparation_stage(self, stage):
        if self.closing or self.pending_recognition:
            return
        self._set_status('正在预热模型…' if stage == 'warming' else '正在预加载模型…', 'busy')

    @Slot(object, str, str, str)
    def _device_prepared(self, gpu_name, device, note, error):
        self.probing = False
        self.is_ready = not error
        self.gpu_name = gpu_name
        self.device = device
        pending, self.pending_recognition = self.pending_recognition, False
        if self.closing:
            QTimer.singleShot(0, self.close)
            return
        self._refresh_controls()
        if error:
            self.result_heading.setText('模型准备失败')
            self.result_detail.setText('可重新识别，或在设置中切换设备。')
            self._set_status('模型准备失败，请检查配置或切换设备。', 'warning', error)
        elif pending and self.source is not None:
            self._start_recognition()
        elif note:
            self._set_status(note, 'warning')
        else:
            self._idle_status()

    @Slot(QAction)
    def _device_selected(self, action):
        selected = action.data()
        if selected == self.config.device:
            return
        try:
            self.config.save_device(selected)
        except (OSError, ValueError) as exc:
            self.device_actions[self.config.device].setChecked(True)
            self._set_status('无法保存设备设置。', 'warning', str(exc))
            return
        self._reset_results()
        self._prepare_selected()

    def _open_dialog(self):
        if self.closing:
            return
        from lpr.image_input import SUPPORTED_EXTENSIONS

        patterns = ' '.join('*' + suffix for suffix in sorted(SUPPORTED_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, '导入图片', str(self.last_directory),
                                               f'图像 ({patterns});;所有文件 (*)')
        if path:
            self.open_path(path)

    def _save_detection(self):
        if self.result is None or self.source is None:
            return
        suggested = self.last_directory / f'{self.source.path.stem}_检测.png'
        path, selected_filter = QFileDialog.getSaveFileName(self, '保存检测图', str(suggested),
                                                            'PNG 图像 (*.png);;JPEG 图像 (*.jpg *.jpeg)')
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix('.jpg' if selected_filter.startswith('JPEG') else '.png')
        if target.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            self._set_status('请选择 PNG 或 JPEG 文件。', 'warning')
        elif self.preview.detection_image().save(str(target)):
            self._set_status(f'已保存检测图：{target.name}', 'success', str(target))
        else:
            self._set_status('无法保存检测图。', 'warning', str(target))

    def _copy_plate(self, index, text):
        QApplication.clipboard().setText(text)
        self.plate_list.setCurrentRow(index)
        self._set_status('已复制车牌号。', 'success')

    @Slot(object)
    def _accept_drop(self, urls):
        if len(urls) != 1 or not urls[0].isLocalFile():
            self._set_status('请拖入一张本地图片。', 'warning')
            return
        self.open_path(urls[0].toLocalFile())

    def open_path(self, path):
        if self.closing:
            return False
        try:
            source = read_image(path)
        except ValueError as exc:
            self._set_status(str(exc), 'warning')
            return False
        self.generation += 1
        self.source = source
        self.last_directory = source.path.resolve().parent
        self._reset_results()
        self.canvas.setCurrentWidget(self.preview)
        self.preview.set_image(source)
        self.filename.setText(source.path.name)
        self.filename.setToolTip(str(source.path.resolve()))
        self._refresh_controls()
        self._idle_status()
        return True

    def _clear(self):
        if self.closing or self.source is None:
            return
        self.generation += 1
        self.source = None
        self._reset_results()
        self.preview.set_image(None)
        self.canvas.setCurrentIndex(0)
        self.filename.setText('尚未导入图片')
        self.filename.setToolTip('')
        self.zoom_text.setText('—')
        self._refresh_controls()
        self._idle_status()

    def _show_view(self, index):
        self.views.button(index).setChecked(True)
        self.preview.show_detection(index == 1)

    def _reset_results(self):
        self.pending_recognition = False
        self.result = None
        self.plate_list.clear()
        self.count.setText('0 块')
        self.result_stack.setCurrentIndex(0)
        self.result_heading.setText('等待识别')
        self.result_detail.setText('识别后将在此处显示车牌。')
        self.preview.set_scanning(False)
        self.preview.set_predictions([])
        self._show_view(0)

    def _refresh_controls(self):
        has_image = self.source is not None
        idle = self.active_job is None and not self.closing
        self.open_button.setEnabled(not self.closing)
        self.clear_button.setEnabled(has_image and not self.closing)
        self.start_button.setEnabled(has_image and idle and not self.pending_recognition)
        self.save_button.setEnabled(self.result is not None and not self.closing)
        self.auto_action.setEnabled(idle and not self.probing)
        self.cpu_action.setEnabled(idle and not self.probing)
        self.cuda_action.setEnabled(idle and not self.probing and self.gpu_name is not None)
        self.settings_button.setEnabled(not self.closing)
        self.original_button.setEnabled(has_image)
        self.detection_button.setEnabled(self.result is not None)
        for control in (self.zoom_out, self.zoom_in, self.zoom_fit):
            control.setEnabled(has_image)

    def _set_status(self, text, tone='normal', detail=''):
        self.status_icon.set_tone(tone)
        self.status_text.setText(text)
        self.status_text.setToolTip(detail or text)
        if self.status_text.property('tone') != tone:
            self.status_text.setProperty('tone', tone)
            self.status_text.style().unpolish(self.status_text)
            self.status_text.style().polish(self.status_text)

    def _idle_status(self):
        if self.active_job is not None:
            self._set_status('上一项识别仍在后台结束…', 'busy')
        elif self.probing:
            self._set_status('模型准备完成后将自动识别。' if self.pending_recognition
                             else '正在后台准备推理…', 'busy')
        elif not self.is_ready:
            self._set_status('推理环境不可用。', 'warning')
        elif self.source is None:
            self._set_status('就绪，请导入图片。')
        else:
            self._set_status('图片已就绪，可以开始识别。')

    def _start_recognition(self):
        if not self.start_button.isEnabled():
            return
        if self.probing:
            self.pending_recognition = True
            self.result_heading.setText('已排队')
            self.result_detail.setText('模型准备完成后自动识别。')
            self._refresh_controls()
            self._idle_status()
            return
        self.generation += 1
        self.active_job = self.generation
        self._reset_results()
        self._refresh_controls()
        self.result_heading.setText('正在识别')
        self.result_detail.setText('正在处理这张图片。')
        self._set_status('正在准备推理…', 'busy')
        self.preview.set_scanning(True)
        self.request_recognition.emit(self.active_job, self.source, self.device)

    @Slot(int, str)
    def _job_stage(self, token, stage):
        if token != self.generation or self.closing:
            return
        message = '正在加载模型…' if stage == 'loading' else '正在识别…'
        self._set_status(message, 'busy')

    def _end_job(self, token):
        self.active_job = None
        self.preview.set_scanning(False)
        if self.closing:
            QTimer.singleShot(0, self.close)
            return False
        if token == self.generation:
            return True
        self._refresh_controls()
        self._idle_status()
        return False

    @Slot(int, object)
    def _job_completed(self, token, result):
        if not self._end_job(token):
            return
        self.result = result
        self.is_ready = True
        self.device = result.device
        self._populate_results(result.plates)
        self._refresh_controls()
        self._show_view(1)
        if result.plates:
            self.plate_list.setCurrentRow(0)
            self._set_status(f'识别完成，共找到 {len(result.plates)} 块车牌。', 'success')
        else:
            self._set_status('识别完成，未检测到车牌。', 'warning')

    @Slot(int, str, str)
    def _job_failed(self, token, title, detail):
        if not self._end_job(token):
            return
        self.result_heading.setText('识别失败')
        self.result_detail.setText(title)
        self._set_status(title, 'warning', detail)
        self._refresh_controls()

    def _populate_results(self, plates):
        self.count.setText(f'{len(plates)} 块')
        self.preview.set_predictions(plates)
        if not plates:
            self.result_heading.setText('未检测到车牌')
            self.result_detail.setText('没有达到当前阈值的识别结果。')
            return
        for index, plate in enumerate(plates):
            text = plate.prediction['text']
            row = QListWidgetItem()
            row.setData(Qt.ItemDataRole.AccessibleTextRole, f'{index + 1:02} {text}')
            row.setSizeHint(QSize(1, 104))
            self.plate_list.addItem(row)
            self.plate_list.setItemWidget(row, self._plate_row(index, plate))
        self.result_stack.setCurrentWidget(self.plate_list)

    def _plate_row(self, index, plate):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(13, 10, 13, 10)
        layout.setSpacing(7)
        first = QHBoxLayout()
        first.setSpacing(10)
        number = label(f'{index + 1:02}', 'plateIndex')
        number.setFixedSize(28, 22)
        number.setAlignment(ALIGN_CENTER)
        text = plate.prediction['text']
        plate_text = label(text or '无法转写', 'plateText')
        font = QFont('Consolas')
        font.setStyleHint(QFont.StyleHint.Monospace)
        plate_text.setFont(font)
        if len(text) > 10:
            plate_text.setStyleSheet('font-size: 17px;')
        first.addWidget(number)
        first.addWidget(plate_text, 1)
        copy = button('复制', 'zoom', 'copy')
        copy.setToolTip('复制车牌号')
        copy.setEnabled(bool(text))
        copy.clicked.connect(lambda: self._copy_plate(index, text))
        first.addWidget(copy)
        layout.addLayout(first)
        second = QHBoxLayout()
        second.setSpacing(13)
        crop = label('', 'plateCrop')
        crop.setFixedSize(152, 40)
        crop.setAlignment(ALIGN_CENTER)
        if plate.crop_rgb is None:
            crop.setText('矫正区域不可用')
        else:
            pixmap = image_pixmap(plate.crop_rgb, QImage.Format.Format_RGB888)
            crop.setPixmap(pixmap.scaled(148, 37, Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation))
        second.addWidget(crop)
        meta = QVBoxLayout()
        meta.setSpacing(3)
        color = PLATE_COLORS.get(plate.color, '未知')
        meta.addWidget(label(f'{len(text)} 个字符 · {color}', 'plateMeta'))
        score = label(f"模型得分  {plate.prediction['score']:.3f}", 'plateScore')
        score.setToolTip('检测分数 × OCR 置信度')
        meta.addWidget(score)
        second.addLayout(meta, 1)
        layout.addLayout(second)
        return widget

    @Slot(int)
    def _pick_plate(self, index):
        self.plate_list.setCurrentRow(index)
        self.plate_list.scrollToItem(self.plate_list.item(index))

    @Slot(int)
    def _result_selected(self, index):
        if index >= 0:
            self._show_view(1)
        self.preview.select_plate(index)

    def closeEvent(self, event):
        if (self.probing or self.active_job is not None) and self.thread.isRunning():
            self.closing = True
            self._set_status('后台任务结束后将自动关闭…', 'busy')
            self._refresh_controls()
            event.ignore()
            return
        self.thread.quit()
        self.thread.wait()
        super().closeEvent(event)


def main():
    startup_image = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    configure_workspace()
    if sys.platform == 'win32':
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('MLPR.Desktop')
    app = QApplication(sys.argv)
    app.setApplicationName('MLPR')
    app.setWindowIcon(QIcon(str(APP_ICON)))
    if sys.platform == 'win32':
        app.setFont(QFont('Microsoft YaHei UI', 10))
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    try:
        window = MainWindow()
    except (OSError, ValueError) as exc:
        QMessageBox.critical(None, 'MLPR', f'无法读取配置：{exc}')
        return 2
    window.show()
    if startup_image:
        window.open_path(startup_image)
    return app.exec()
