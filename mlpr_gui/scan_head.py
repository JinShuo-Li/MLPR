"""Display the rendered, downward-tilted camera at the center of the preview."""

from pathlib import Path

from PySide6.QtCore import QLineF, QRectF, Slot
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget


FRAME_WIDTH = 180
FRAME_HEIGHT = 144
FRAME_COLUMNS = 7
FRAME_COUNT = 35


class ScanHead(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(83)
        self.setAccessibleName('扫描探头')
        self.sheet = QPixmap(str(Path(__file__).with_name('assets') / 'scan_head.png'))
        self.frame = FRAME_COUNT // 2
        self.scanning = False

    @Slot(float, bool)
    def set_pose(self, position, scanning):
        frame = round((position + 1) * (FRAME_COUNT - 1) / 2)
        if (frame, scanning) != (self.frame, self.scanning):
            self.frame, self.scanning = frame, scanning
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor('#0d1117'))
        center = self.width() / 2
        y = self.height() / 2
        painter.setPen(QPen(QColor('#2a4753' if self.scanning else '#25313b'), 1))
        for side in (-1, 1):
            start = center + side * 54
            end = center + side * 88
            painter.drawLine(QLineF(start, y, end, y))
            painter.drawLine(QLineF(start, y - 3, start, y + 3))
            painter.drawLine(QLineF(end, y - 2, end, y + 2))
        source = QRectF((self.frame % FRAME_COLUMNS) * FRAME_WIDTH,
                        (self.frame // FRAME_COLUMNS) * FRAME_HEIGHT, FRAME_WIDTH, FRAME_HEIGHT)
        destination = QRectF(center - 50, 0, 100, 80)
        if not self.sheet.isNull():
            painter.drawPixmap(destination, self.sheet, source)
        painter.setPen(QColor('#202c35'))
        painter.drawLine(QLineF(0, self.height() - 1, self.width(), self.height() - 1))
